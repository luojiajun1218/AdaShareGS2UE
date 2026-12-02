#include "4DGSPlayerActor.h"
#include "AdaShareGSStreamDecoder.h"
#include "NanoGSGaussianSplatComponent.h"
#include "GaussianDataTypes.h"
#include "PLYFileReader.h"
#include "Async/Async.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "HAL/CriticalSection.h"
#include "HAL/PlatformTime.h"
#include "HAL/IConsoleManager.h"
#include "Engine/Engine.h"
#include "ProfilingDebugging/CpuProfilerTrace.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/ScopeLock.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include <atomic>

DEFINE_LOG_CATEGORY_STATIC(LogAdaShareGSPlayer, Log, All);

struct FAdaShareGSLoadedFrame
{
    int32 Number = -1;
    FString Folder;
    TSharedPtr<FGaussianDynamicFrameData> Data;
    double LoadTimeMs = 0.0;
    FString Error;
};

struct FAdaShareGSBitstreamSession
{
    FString Folder;
    FAdaShareGSStreamDecoder Decoder;
    FCriticalSection DecoderMutex; // Protects Decoder access between synchronous ShowFrame and background worker

    FCriticalSection QueueMutex;
    TArray<TSharedPtr<FAdaShareGSLoadedFrame>> ReadyFrames;
    // Protected by DecoderMutex. Only exclusively owned slots can be rewritten:
    // queued frames and render-thread uploads keep their own shared references.
    TArray<TSharedPtr<FGaussianDynamicFrameData>> FramePool;

    TSharedPtr<FGaussianDynamicFrameData> AcquireFrame()
    {
        for (const auto& Frame : FramePool)
        {
            if (Frame.IsUnique()) return Frame;
        }
        if (FramePool.Num() >= TargetPrefetchDepth.load() + 4) return nullptr;
        return FramePool.Add_GetRef(MakeShared<FGaussianDynamicFrameData>());
    }

    std::atomic<bool> bCancel{ false };
    std::atomic<bool> bWorkerRunning{ false };
    std::atomic<int32> TargetPrefetchDepth{ 4 };
    std::atomic<int32> FirstFrame{ 0 };
    std::atomic<int32> LastFrame{ 0 };
    std::atomic<bool> bLoop{ true };
};

struct FAdaShareGSVRPerformanceScope
{
    struct FSetting { IConsoleVariable* Variable; FString Previous; FString Applied; };
    TArray<FSetting> Settings;
    bool bScenePresetApplied = false;
    bool bVRDensityApplied = false;
    void Set(const TCHAR* Name, const TCHAR* Value)
    {
        if (IConsoleVariable* Var = IConsoleManager::Get().FindConsoleVariable(Name))
        {
            const FString Previous = Var->GetString();
            Var->Set(Value, ECVF_SetByCode);
            Settings.Add({Var, Previous, Var->GetString()});
        }
    }
    ~FAdaShareGSVRPerformanceScope()
    {
        // Restore only our own changes, preserving manual console overrides.
        for (int32 Index = Settings.Num() - 1; Index >= 0; --Index)
        {
            const FSetting& Setting = Settings[Index];
            if (Setting.Variable->GetString() == Setting.Applied)
                Setting.Variable->Set(*Setting.Previous, ECVF_SetByCode);
        }
    }
};
static TWeakPtr<FAdaShareGSVRPerformanceScope> ActiveVRPerformanceScope;

void A4DGSPlayerActor::ApplyVRPerformanceSettings()
{
    const bool bIsVR = GEngine && GEngine->IsStereoscopic3D();
    const bool bNeedScene = bApplyCleanScenePreset;
    const bool bNeedVR = bPreferVRPerformance && bIsVR;
    if (!bNeedScene && !bNeedVR) return;

    if (!VRPerformanceScope.IsValid())
    {
        VRPerformanceScope = ActiveVRPerformanceScope.Pin();
        if (!VRPerformanceScope.IsValid())
        {
            VRPerformanceScope = MakeShared<FAdaShareGSVRPerformanceScope>();
            ActiveVRPerformanceScope = VRPerformanceScope;
        }
    }

    if (bNeedScene && !VRPerformanceScope->bScenePresetApplied)
    {
        VRPerformanceScope->bScenePresetApplied = true;
        // Display-ready splats do not need Lumen GI/Reflections, VSM, clouds, or heavy post-processing.
        const TCHAR* Disabled[] = {
            TEXT("r.DynamicGlobalIlluminationMethod"),
            TEXT("r.ReflectionMethod"),
            TEXT("r.Lumen.DiffuseIndirect.Allow"),
            TEXT("r.Lumen.Reflections.Allow"),
            TEXT("r.Shadow.Virtual.Enable"),
            TEXT("r.ShadowQuality"),
            TEXT("r.VolumetricCloud"),
            TEXT("r.VolumetricFog"),
            TEXT("r.MotionBlurQuality"),
            TEXT("r.DepthOfFieldQuality"),
            TEXT("r.SSR.Quality"),
            TEXT("r.SSGI.Quality"),
            TEXT("r.AmbientOcclusionLevels"),
            TEXT("r.DistanceFieldAO")
        };
        for (const TCHAR* Name : Disabled) VRPerformanceScope->Set(Name, TEXT("0"));
        UE_LOG(LogAdaShareGSPlayer, Log, TEXT("AdaShareGS clean scene preset enabled (Lumen/VSM/Shadows/Fog/AO disabled). Restores on EndPlay."));
    }

    if (bNeedVR && !VRPerformanceScope->bVRDensityApplied)
    {
        VRPerformanceScope->bVRDensityApplied = true;
        const float Density = FMath::Clamp(VRPixelDensity, 0.5f, 1.0f);
        if (IConsoleVariable* Var = IConsoleManager::Get().FindConsoleVariable(TEXT("vr.PixelDensity")))
        {
            VRPerformanceScope->Set(TEXT("vr.PixelDensity"), *FString::SanitizeFloat(FMath::Min(Density, Var->GetFloat())));
        }
        UE_LOG(LogAdaShareGSPlayer, Log, TEXT("VR pixel density preset enabled (requested %.2f). Restores on EndPlay."), Density);
    }
}

static bool ParsePlyCameraJsonObject(const TSharedPtr<FJsonObject>& Obj, FVector& OutLocalLocation, FRotator& OutLocalRotation)
{
    if (!Obj.IsValid()) return false;

    const TArray<TSharedPtr<FJsonValue>>* PosArr = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* RotRows = nullptr;
    if (!Obj->TryGetArrayField(TEXT("position"), PosArr) || !PosArr || PosArr->Num() != 3 ||
        !Obj->TryGetArrayField(TEXT("rotation"), RotRows) || !RotRows || RotRows->Num() != 3)
    {
        return false;
    }

    double Pos[3];
    for (int32 i = 0; i < 3; ++i)
    {
        if (!(*PosArr)[i].IsValid() || !(*PosArr)[i]->TryGetNumber(Pos[i]) || !FMath::IsFinite(Pos[i]))
        {
            return false;
        }
    }

    double R[3][3];
    for (int32 r = 0; r < 3; ++r)
    {
        const TArray<TSharedPtr<FJsonValue>>* Row = nullptr;
        if (!(*RotRows)[r].IsValid() || !(*RotRows)[r]->TryGetArray(Row) || !Row || Row->Num() != 3)
        {
            return false;
        }
        for (int32 c = 0; c < 3; ++c)
        {
            if (!(*Row)[c].IsValid() || !(*Row)[c]->TryGetNumber(R[r][c]) || !FMath::IsFinite(R[r][c]))
            {
                return false;
            }
        }
    }

    // PLY (X-right, Y-down, Z-forward, m) -> UE local (X-forward, Y-right, Z-up, cm)
    OutLocalLocation = FVector(Pos[2] * 100.0, Pos[0] * 100.0, -Pos[1] * 100.0);

    // c2w columns in PLY: col0 = Right, col1 = Down (-Up), col2 = Forward
    const FVector ForwardUE = FVector(R[2][2], R[0][2], -R[1][2]).GetSafeNormal();
    const FVector UpUE = FVector(-R[2][1], -R[0][1], R[1][1]).GetSafeNormal();
    if (ForwardUE.IsNearlyZero() || UpUE.IsNearlyZero())
    {
        return false;
    }
    OutLocalRotation = FRotationMatrix::MakeFromXZ(ForwardUE, UpUE).Rotator();
    return true;
}

static TSharedPtr<FAdaShareGSLoadedFrame> ReadAdaShareGSPlyFrame(const FString& Folder, int32 Number)
{
    const double StartSeconds = FPlatformTime::Seconds();
    TSharedPtr<FAdaShareGSLoadedFrame> Frame = MakeShared<FAdaShareGSLoadedFrame>();
    Frame->Number = Number;
    Frame->Folder = Folder;
    Frame->Data = MakeShared<FGaussianDynamicFrameData>();
    const FString Path = FPaths::Combine(Folder, FString::Printf(TEXT("frame_%06d.ply"), Number));
    if (!FPLYFileReader::ReadPLYToDynamicFrame(Path, *Frame->Data, Frame->Error))
    {
        Frame->Error = FString::Printf(TEXT("%s: %s"), *Path, *Frame->Error);
    }
    else if (Frame->Data->SplatCount <= 0)
    {
        Frame->Error = FString::Printf(TEXT("%s: frame contains no splats"), *Path);
    }
    Frame->LoadTimeMs = (FPlatformTime::Seconds() - StartSeconds) * 1000.0;
    return Frame;
}

A4DGSPlayerActor::A4DGSPlayerActor()
{
    PrimaryActorTick.bCanEverTick = true;
    SplatComponent = CreateDefaultSubobject<UGaussianSplatComponent>(TEXT("GaussianSplats"));
    // Prevent NanoGS's legacy single-asset 4DGS clock from fighting A4DGSPlayerActor.
    SplatComponent->bAutoPlay = false;
    SetRootComponent(SplatComponent);

    // Default to the native C++ AdaShareGS compressed bitstream path.
    FramesDirectory.Path = TEXT("Saved/My4DGS/flame_steak_baseline_300");
}

void A4DGSPlayerActor::BeginPlay()
{
    Super::BeginPlay();
    ApplyVRPerformanceSettings();
    if (bPlayOnBegin) Play();
}

void A4DGSPlayerActor::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    bPlaying = false;
    StopBitstreamWorker();
    BitstreamSession.Reset();
    ClearPrefetchQueue();
    VRPerformanceScope.Reset();
    if (SplatComponent)
    {
        SplatComponent->ClearDynamicFrame();
    }
    Super::EndPlay(EndPlayReason);
}

bool A4DGSPlayerActor::TryLoadStreamDefaultCamera(FVector& OutLocalLocation, FRotator& OutLocalRotation) const
{
    if (!bUseStreamDefaultCamera || FramesDirectory.Path.IsEmpty())
    {
        return false;
    }

    const FString Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), FramesDirectory.Path);
    FString ParentCameras = FPaths::Combine(Folder, TEXT("../../cameras.json"));
    FPaths::CollapseRelativeDirectories(ParentCameras);
    const TArray<FString> Candidates = {
        FPaths::Combine(Folder, TEXT("default_camera.json")),
        FPaths::Combine(Folder, TEXT("cameras.json")),
        ParentCameras
    };

    for (const FString& Path : Candidates)
    {
        if (!FPaths::FileExists(Path)) continue;

        FString Text;
        if (!FFileHelper::LoadFileToString(Text, *Path)) continue;

        TSharedPtr<FJsonValue> RootVal;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), RootVal) || !RootVal.IsValid())
        {
            continue;
        }

        if (RootVal->Type == EJson::Object)
        {
            if (ParsePlyCameraJsonObject(RootVal->AsObject(), OutLocalLocation, OutLocalRotation))
            {
                return true;
            }
        }
        else if (RootVal->Type == EJson::Array)
        {
            const TArray<TSharedPtr<FJsonValue>>& Arr = RootVal->AsArray();
            TSharedPtr<FJsonObject> FallbackObj;
            for (const TSharedPtr<FJsonValue>& Entry : Arr)
            {
                if (!Entry.IsValid() || Entry->Type != EJson::Object) continue;
                TSharedPtr<FJsonObject> Obj = Entry->AsObject();
                if (!FallbackObj.IsValid()) FallbackObj = Obj;
                FString Name;
                if (Obj->TryGetStringField(TEXT("img_name"), Name) && Name.Equals(TEXT("cam00"), ESearchCase::IgnoreCase))
                {
                    if (ParsePlyCameraJsonObject(Obj, OutLocalLocation, OutLocalRotation))
                    {
                        return true;
                    }
                }
            }
            if (FallbackObj.IsValid() && ParsePlyCameraJsonObject(FallbackObj, OutLocalLocation, OutLocalRotation))
            {
                return true;
            }
        }
    }

    return false;
}

FTransform A4DGSPlayerActor::GetDefaultCameraWorldTransform() const
{
    FVector LocalLoc = DefaultCameraLocalLocation;
    FRotator LocalRot = DefaultCameraLocalRotation;
    TryLoadStreamDefaultCamera(LocalLoc, LocalRot);

    const FTransform LocalCam(LocalRot, LocalLoc);
    return LocalCam * GetActorTransform();
}

void A4DGSPlayerActor::StopBitstreamWorker()
{
    if (BitstreamSession.IsValid())
    {
        BitstreamSession->bCancel.store(true);
        FScopeLock Lock(&BitstreamSession->QueueMutex);
        BitstreamSession->ReadyFrames.Reset();
    }
}

bool A4DGSPlayerActor::EnsureBitstreamSession(const FString& Folder)
{
    if (BitstreamSession.IsValid() && BitstreamSession->Folder == Folder && BitstreamSession->Decoder.IsOpen())
    {
        return true;
    }

    StopBitstreamWorker();
    BitstreamSession.Reset();

    TSharedPtr<FAdaShareGSBitstreamSession> NewSession = MakeShared<FAdaShareGSBitstreamSession>();
    NewSession->Folder = Folder;

    const double StartSec = FPlatformTime::Seconds();
    FString Error;
    if (!NewSession->Decoder.Open(Folder, Error))
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Failed to open AdaShareGS bitstream '%s': %s"), *Folder, *Error);
        return false;
    }
    const double OpenMs = (FPlatformTime::Seconds() - StartSec) * 1000.0;
    UE_LOG(LogAdaShareGSPlayer, Log, TEXT("Opened AdaShareGS native bitstream '%s' in %.1f ms (frames %d..%d, %d splats, SHBands=%d)"),
        *Folder, OpenMs, NewSession->Decoder.GetFirstFrame(), NewSession->Decoder.GetLastFrame(),
        NewSession->Decoder.GetSplatCount(), NewSession->Decoder.GetSHBands());

    BitstreamSession = MoveTemp(NewSession);
    return true;
}

void A4DGSPlayerActor::KickBitstreamWorker()
{
    if (!bPlaying || !bUsingBitstream || !BitstreamSession.IsValid()) return;

    BitstreamSession->bCancel.store(false);
    BitstreamSession->TargetPrefetchDepth.store(FMath::Clamp(PrefetchFrames, 1, 16));
    BitstreamSession->FirstFrame.store(FirstFrame);
    BitstreamSession->LastFrame.store(LastFrame);
    BitstreamSession->bLoop.store(bLoop);

    {
        FScopeLock Lock(&BitstreamSession->QueueMutex);
        if (BitstreamSession->ReadyFrames.Num() >= BitstreamSession->TargetPrefetchDepth.load())
        {
            return;
        }
    }

    bool bExpected = false;
    if (!BitstreamSession->bWorkerRunning.compare_exchange_strong(bExpected, true))
    {
        return; // Worker already active
    }

    TSharedPtr<FAdaShareGSBitstreamSession> Session = BitstreamSession;
    Async(EAsyncExecution::ThreadPool, [Session]()
    {
        while (!Session->bCancel.load())
        {
            {
                FScopeLock QLock(&Session->QueueMutex);
                if (Session->ReadyFrames.Num() >= Session->TargetPrefetchDepth.load())
                {
                    break;
                }
            }

            const int32 First = Session->FirstFrame.load();
            const int32 Last = Session->LastFrame.load();
            const bool bShouldLoop = Session->bLoop.load();

            TSharedPtr<FAdaShareGSLoadedFrame> Frame = MakeShared<FAdaShareGSLoadedFrame>();
            Frame->Folder = Session->Folder;

            bool bReachedEnd = false;
            {
                FScopeLock DLock(&Session->DecoderMutex);
                Frame->Data = Session->AcquireFrame();
                if (!Frame->Data.IsValid()) break; // Bounded memory when render thread falls behind.
                if (Session->bCancel.load())
                {
                    break;
                }
                const int32 Cur = Session->Decoder.GetCurrentFrame();
                if (First == Last || (Cur >= Last && !bShouldLoop))
                {
                    bReachedEnd = true;
                }
                else
                {
                    const double StartSec = FPlatformTime::Seconds();
                    const int32 NextTarget = (Cur >= Last || Cur < First) ? First : (Cur + 1);
                    FString Error;
                    bool bOk = false;
                    if (NextTarget == Cur + 1)
                    {
                        bOk = Session->Decoder.StepNextFrame(Error);
                    }
                    else
                    {
                        bOk = Session->Decoder.SeekToFrame(NextTarget, Error);
                    }

                    if (bOk)
                    {
                        Session->Decoder.BuildDynamicFrame(*Frame->Data);
                        Frame->Number = Session->Decoder.GetCurrentFrame();
                        if (Frame->Data->SplatCount <= 0)
                        {
                            Frame->Error = FString::Printf(TEXT("Decoded frame %d contains no splats"), Frame->Number);
                        }
                    }
                    else
                    {
                        Frame->Number = NextTarget;
                        Frame->Error = Error;
                    }
                    Frame->LoadTimeMs = (FPlatformTime::Seconds() - StartSec) * 1000.0;
                }
            }

            if (bReachedEnd || Session->bCancel.load())
            {
                break;
            }

            const bool bHadError = !Frame->Error.IsEmpty();
            {
                FScopeLock QLock(&Session->QueueMutex);
                if (!Session->bCancel.load())
                {
                    Session->ReadyFrames.Add(MoveTemp(Frame));
                }
            }
            if (bHadError)
            {
                break;
            }
        }

        Session->bWorkerRunning.store(false);
    });
}

bool A4DGSPlayerActor::LoadSequenceMetadata()
{
    const FString Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), FramesDirectory.Path);
    bUsingBitstream = FAdaShareGSStreamDecoder::IsBitstreamDirectory(Folder);
    PlaybackMode = bUsingBitstream ? TEXT("AdaShareGS Native Bitstream") : TEXT("PLY Sequence");

    if (bUsingBitstream)
    {
        if (!EnsureBitstreamSession(Folder))
        {
            return false;
        }
        if (bUseSequenceMetadata)
        {
            FirstFrame = BitstreamSession->Decoder.GetFirstFrame();
            LastFrame = BitstreamSession->Decoder.GetLastFrame();
        }
        return true;
    }

    if (!bUseSequenceMetadata) return true;
    const FString Path = FPaths::Combine(Folder, TEXT("sequence.json"));
    if (!FPaths::FileExists(Path)) return true; // Manual frame settings remain supported.
    FString Text;
    TSharedPtr<FJsonObject> Json;
    if (!FFileHelper::LoadFileToString(Text, *Path) ||
        !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Json) || !Json.IsValid())
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Could not read sequence metadata: %s"), *Path);
        return false;
    }
    FString Format;
    double First = -1, Last = -1, Fps = 0;
    const bool bValidFormat = Json->TryGetStringField(TEXT("format"), Format) &&
        (Format == TEXT("adasharegs-ply-sequence-v1") || Format == TEXT("my4dgs-ply-sequence-v1"));
    if (!bValidFormat ||
        !Json->TryGetNumberField(TEXT("first_frame"), First) || !Json->TryGetNumberField(TEXT("last_frame"), Last) ||
        !Json->TryGetNumberField(TEXT("fps"), Fps) || !FMath::IsFinite(First) || !FMath::IsFinite(Last) ||
        !FMath::IsFinite(Fps) || First < 0 || Last < First || Last > MAX_int32 || Fps <= 0 || Fps > 1000 ||
        static_cast<double>(static_cast<int32>(First)) != First || static_cast<double>(static_cast<int32>(Last)) != Last)
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Invalid sequence metadata: %s"), *Path);
        return false;
    }
    FirstFrame = static_cast<int32>(First);
    LastFrame = static_cast<int32>(Last);
    FramesPerSecond = static_cast<float>(Fps);
    return true;
}

void A4DGSPlayerActor::ClearPrefetchQueue()
{
    PrefetchQueue.Reset();
    LastQueuedFrame = CurrentFrame;
}

int32 A4DGSPlayerActor::GetNextFrameNumber(int32 AfterFrame) const
{
    if (FirstFrame < 0 || LastFrame < FirstFrame) return -1;
    if (FirstFrame == LastFrame) return -1;
    if (AfterFrame < FirstFrame || AfterFrame >= LastFrame)
    {
        if (!bLoop && AfterFrame >= LastFrame) return -1;
        return FirstFrame;
    }
    return AfterFrame + 1;
}

void A4DGSPlayerActor::Play()
{
    bPlaying = false;
    StopBitstreamWorker();
    ClearPrefetchQueue();
    if (FramesDirectory.Path.IsEmpty() || !LoadSequenceMetadata() ||
        FirstFrame < 0 || LastFrame < FirstFrame || !FMath::IsFinite(FramesPerSecond) || FramesPerSecond <= 0.0f)
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Choose a stream folder and valid playback settings."));
        return;
    }
    const FString Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), FramesDirectory.Path);
    if (LoadedFolder != Folder || CurrentFrame < FirstFrame || CurrentFrame > LastFrame)
    {
        if (!ShowFrame(FirstFrame)) return;
    }
    AccumulatedSeconds = 0.0;
    LastAppliedFrameTime = FPlatformTime::Seconds();
    ActualPlaybackFPS = 0.0f;
    bPlaying = true;
    LastQueuedFrame = CurrentFrame;
    if (bUsingBitstream)
    {
        KickBitstreamWorker();
    }
    else
    {
        FillPrefetchQueue();
    }
}

void A4DGSPlayerActor::Pause()
{
    bPlaying = false;
    StopBitstreamWorker();
}

bool A4DGSPlayerActor::ApplyLoadedFrame(const TSharedPtr<FAdaShareGSLoadedFrame>& Frame)
{
    if (!Frame.IsValid() || !Frame->Error.IsEmpty() || !Frame->Data.IsValid() || Frame->Data->SplatCount <= 0)
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Cannot read frame: %s"), Frame.IsValid() ? *Frame->Error : TEXT("invalid result"));
        bPlaying = false;
        StopBitstreamWorker();
        ClearPrefetchQueue();
        return false;
    }
    if (!SplatComponent)
    {
        bPlaying = false;
        return false;
    }

    SplatComponent->UpdateDynamicFrame(Frame->Data.ToSharedRef());

    const double Now = FPlatformTime::Seconds();
    if (LastAppliedFrameTime > 0.0 && Now > LastAppliedFrameTime)
    {
        const float InstantFPS = static_cast<float>(1.0 / (Now - LastAppliedFrameTime));
        ActualPlaybackFPS = (ActualPlaybackFPS > 0.0f)
            ? FMath::Lerp(ActualPlaybackFPS, InstantFPS, 0.2f)
            : InstantFPS;
    }
    LastAppliedFrameTime = Now;
    LastFrameLoadMs = static_cast<float>(Frame->LoadTimeMs);
    CurrentSplatCount = Frame->Data->SplatCount;
    CurrentFrame = Frame->Number;
    LoadedFolder = Frame->Folder;
    return true;
}

bool A4DGSPlayerActor::ShowFrame(int32 FrameNumber)
{
    StopBitstreamWorker();
    ClearPrefetchQueue();
    if (FrameNumber < 0 || FramesDirectory.Path.IsEmpty())
    {
        UE_LOG(LogAdaShareGSPlayer, Error, TEXT("Choose a stream folder and a non-negative frame number."));
        bPlaying = false;
        return false;
    }

    const FString Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), FramesDirectory.Path);
    bUsingBitstream = FAdaShareGSStreamDecoder::IsBitstreamDirectory(Folder);
    PlaybackMode = bUsingBitstream ? TEXT("AdaShareGS Native Bitstream") : TEXT("PLY Sequence");

    TSharedPtr<FAdaShareGSLoadedFrame> Loaded;
    if (bUsingBitstream)
    {
        if (!EnsureBitstreamSession(Folder))
        {
            bPlaying = false;
            return false;
        }
        Loaded = MakeShared<FAdaShareGSLoadedFrame>();
        Loaded->Folder = Folder;
        Loaded->Number = FrameNumber;
        Loaded->Data = MakeShared<FGaussianDynamicFrameData>();

        const double StartSec = FPlatformTime::Seconds();
        {
            FScopeLock DLock(&BitstreamSession->DecoderMutex);
            if (!BitstreamSession->Decoder.SeekToFrame(FrameNumber, Loaded->Error))
            {
                Loaded->Data.Reset();
            }
            else
            {
                BitstreamSession->Decoder.BuildDynamicFrame(*Loaded->Data);
            }
        }
        Loaded->LoadTimeMs = (FPlatformTime::Seconds() - StartSec) * 1000.0;
    }
    else
    {
        Loaded = ReadAdaShareGSPlyFrame(Folder, FrameNumber);
    }

    if (!ApplyLoadedFrame(Loaded)) return false;
    AccumulatedSeconds = 0.0;
    LastQueuedFrame = CurrentFrame;
    if (bPlaying)
    {
        if (bUsingBitstream) KickBitstreamWorker();
        else FillPrefetchQueue();
    }
    return true;
}

void A4DGSPlayerActor::FillPrefetchQueue()
{
    if (!bPlaying || bUsingBitstream) return;
    const int32 TargetDepth = FMath::Clamp(PrefetchFrames, 1, 16);
    if (PrefetchQueue.Num() >= TargetDepth) return;

    const FString Folder = LoadedFolder.IsEmpty()
        ? FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), FramesDirectory.Path)
        : LoadedFolder;

    if (PrefetchQueue.IsEmpty())
    {
        LastQueuedFrame = CurrentFrame;
    }

    while (PrefetchQueue.Num() < TargetDepth)
    {
        const int32 NextFrame = GetNextFrameNumber(LastQueuedFrame);
        if (NextFrame < 0)
        {
            break;
        }
        FPendingFrameEntry Entry;
        Entry.FrameNumber = NextFrame;
        Entry.Future = Async(EAsyncExecution::ThreadPool, [Folder, NextFrame]()
        {
            return ReadAdaShareGSPlyFrame(Folder, NextFrame);
        });
        PrefetchQueue.Add(MoveTemp(Entry));
        LastQueuedFrame = NextFrame;
    }
}

void A4DGSPlayerActor::Tick(float DeltaSeconds)
{
    TRACE_CPUPROFILER_EVENT_SCOPE(AdaShareGS_PlayerTick);
    Super::Tick(DeltaSeconds);
    ApplyVRPerformanceSettings(); // VR session may start after BeginPlay.
    if (!bPlaying || FramesPerSecond <= 0.0f) return;

    if (bUsingBitstream)
    {
        KickBitstreamWorker();
    }
    else
    {
        FillPrefetchQueue();
    }

    AccumulatedSeconds += DeltaSeconds;
    const double FrameDuration = 1.0 / FramesPerSecond;
    if (AccumulatedSeconds < FrameDuration) return;

    if ((CurrentFrame == LastFrame && !bLoop) || FirstFrame == LastFrame)
    {
        Pause();
        return;
    }

    TSharedPtr<FAdaShareGSLoadedFrame> Loaded;
    if (bUsingBitstream)
    {
        if (!BitstreamSession.IsValid()) return;
        {
            FScopeLock QLock(&BitstreamSession->QueueMutex);
            if (BitstreamSession->ReadyFrames.IsEmpty())
            {
                AccumulatedSeconds = FMath::Min(AccumulatedSeconds, FrameDuration * 2.0);
                return;
            }
            Loaded = BitstreamSession->ReadyFrames[0];
            BitstreamSession->ReadyFrames.RemoveAt(0, 1, EAllowShrinking::No);
            AccumulatedSeconds -= FrameDuration;

            if (bDropFramesToMaintainRate)
            {
                while (AccumulatedSeconds >= FrameDuration && !BitstreamSession->ReadyFrames.IsEmpty())
                {
                    if (Loaded.IsValid() && Loaded->Number == LastFrame && !bLoop)
                    {
                        break;
                    }
                    Loaded = BitstreamSession->ReadyFrames[0];
                    BitstreamSession->ReadyFrames.RemoveAt(0, 1, EAllowShrinking::No);
                    AccumulatedSeconds -= FrameDuration;
                }
            }
        }
    }
    else
    {
        if (PrefetchQueue.IsEmpty() || !PrefetchQueue[0].Future.IsReady())
        {
            AccumulatedSeconds = FMath::Min(AccumulatedSeconds, FrameDuration * 2.0);
            return;
        }

        Loaded = PrefetchQueue[0].Future.Get();
        PrefetchQueue.RemoveAt(0, 1, EAllowShrinking::No);
        AccumulatedSeconds -= FrameDuration;

        if (bDropFramesToMaintainRate)
        {
            while (AccumulatedSeconds >= FrameDuration && !PrefetchQueue.IsEmpty() && PrefetchQueue[0].Future.IsReady())
            {
                if (Loaded.IsValid() && Loaded->Number == LastFrame && !bLoop)
                {
                    break;
                }
                Loaded = PrefetchQueue[0].Future.Get();
                PrefetchQueue.RemoveAt(0, 1, EAllowShrinking::No);
                AccumulatedSeconds -= FrameDuration;
            }
        }
    }

    AccumulatedSeconds = FMath::Min(AccumulatedSeconds, FrameDuration);
    if (ApplyLoadedFrame(Loaded))
    {
        if (CurrentFrame == LastFrame && !bLoop)
        {
            Pause();
        }
        else if (bUsingBitstream)
        {
            KickBitstreamWorker();
        }
        else
        {
            FillPrefetchQueue();
        }
    }
}
