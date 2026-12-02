#pragma once

#include "CoreMinimal.h"
#include "Async/Future.h"
#include "GameFramework/Actor.h"
#include "4DGSPlayerActor.generated.h"

class UGaussianSplatComponent;
struct FAdaShareGSLoadedFrame;
struct FAdaShareGSBitstreamSession;
struct FAdaShareGSVRPerformanceScope;

/** Player for AdaShareGS 4DGS sequences: defaults to native C++ compressed bitstream decoding (reference_frame0.npz + *.bin), with optional PLY sequence fallback. */
UCLASS(BlueprintType, meta=(DisplayName="4DGSPlayerActor"))
class ADASHAREGSPLAYER_API A4DGSPlayerActor : public AActor
{
    GENERATED_BODY()
public:
    A4DGSPlayerActor();
    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
    virtual void Tick(float DeltaSeconds) override;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS")
    TObjectPtr<UGaussianSplatComponent> SplatComponent;

    /** Absolute folder path or path relative to the UE project root. Defaults to a native AdaShareGS compressed bitstream folder (containing reference_frame0.npz). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS")
    FDirectoryPath FramesDirectory;

    /** Auto-detect frame range from reference_frame0.npz + motion_*.bin (or sequence.json for PLY folders). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS")
    bool bUseSequenceMetadata = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS", meta=(ClampMin="1", ClampMax="120"))
    float FramesPerSecond = 30.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS", meta=(ClampMin="0"))
    int32 FirstFrame = 0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS", meta=(ClampMin="0"))
    int32 LastFrame = 0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS")
    bool bLoop = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS")
    bool bPlayOnBegin = true;

    /** Load the default camera viewpoint from default_camera.json / cameras.json inside the stream folder when available. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Camera")
    bool bUseStreamDefaultCamera = true;

    /** Fallback actor-local camera location (cm) when no default_camera.json / cameras.json is present. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Camera")
    FVector DefaultCameraLocalLocation = FVector::ZeroVector;

    /** Fallback actor-local camera rotation when no default_camera.json / cameras.json is present. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Camera")
    FRotator DefaultCameraLocalRotation = FRotator::ZeroRotator;

    /** Number of upcoming frames to decode asynchronously ahead of playback. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Streaming", meta=(ClampMin="1", ClampMax="16"))
    int32 PrefetchFrames = 4;

    /** Disable expensive empty-scene lighting/Lumen/VSM/post-process passes during playback (Desktop + VR). Restored on EndPlay. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Performance")
    bool bApplyCleanScenePreset = true;

    /** VR only: lower pixel density for smoother stereo framerate. Restored on EndPlay. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|VR")
    bool bPreferVRPerformance = true;

    /** Render dimensions relative to the OpenXR recommended resolution. 0.75 uses about 56% as many pixels. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|VR", meta=(ClampMin="0.5", ClampMax="1.0"))
    float VRPixelDensity = 0.75f;

    /** Skip already-prefetched frames when behind schedule to maintain target playback rate. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Streaming")
    bool bDropFramesToMaintainRate = true;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS")
    int32 CurrentFrame = -1;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS|Stats")
    FString PlaybackMode = TEXT("AdaShareGS Native Bitstream");

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS|Stats")
    float LastFrameLoadMs = 0.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS|Stats")
    float ActualPlaybackFPS = 0.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category="AdaShareGS|Stats")
    int32 CurrentSplatCount = 0;

    /** Returns the world-space transform of the default camera viewpoint for this 4DGS sequence. */
    UFUNCTION(BlueprintCallable, Category="AdaShareGS|Camera")
    FTransform GetDefaultCameraWorldTransform() const;

    UFUNCTION(BlueprintCallable, Category="AdaShareGS")
    bool ShowFrame(int32 FrameNumber);

    UFUNCTION(BlueprintCallable, Category="AdaShareGS")
    void Play();

    UFUNCTION(BlueprintCallable, Category="AdaShareGS")
    void Pause();

private:
    struct FPendingFrameEntry
    {
        int32 FrameNumber = -1;
        TFuture<TSharedPtr<FAdaShareGSLoadedFrame>> Future;
    };

    bool TryLoadStreamDefaultCamera(FVector& OutLocalLocation, FRotator& OutLocalRotation) const;
    void ApplyVRPerformanceSettings();
    TSharedPtr<FAdaShareGSVRPerformanceScope> VRPerformanceScope;
    bool LoadSequenceMetadata();
    bool EnsureBitstreamSession(const FString& Folder);
    void StopBitstreamWorker();
    void KickBitstreamWorker();
    bool ApplyLoadedFrame(const TSharedPtr<FAdaShareGSLoadedFrame>& Frame);
    int32 GetNextFrameNumber(int32 AfterFrame) const;
    void ClearPrefetchQueue();
    void FillPrefetchQueue();

    TSharedPtr<FAdaShareGSBitstreamSession> BitstreamSession;
    bool bUsingBitstream = true;

    TArray<FPendingFrameEntry> PrefetchQueue;
    int32 LastQueuedFrame = -1;
    FString LoadedFolder;
    bool bPlaying = false;
    double AccumulatedSeconds = 0.0;
    double LastAppliedFrameTime = 0.0;
};
