#if WITH_DEV_AUTOMATION_TESTS

#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "PLYFileReader.h"
#include "AdaShareGSStreamDecoder.h"
#include "AdaShareGSNpzReader.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAdaShareGSBridgePlyTest, "AdaShareGS.Bridge.ReadStandardPly",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAdaShareGSBridgePlyTest::RunTest(const FString& Parameters)
{
    const FString Filename = FPaths::CreateTempFilename(*FPaths::ProjectSavedDir(), TEXT("adasharegs_"), TEXT(".ply"));
    FString Header = TEXT("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
    const TCHAR* Names[] = { TEXT("x"), TEXT("y"), TEXT("z"), TEXT("f_dc_0"), TEXT("f_dc_1"),
        TEXT("f_dc_2"), TEXT("opacity"), TEXT("scale_0"), TEXT("scale_1"), TEXT("scale_2"),
        TEXT("rot_0"), TEXT("rot_1"), TEXT("rot_2"), TEXT("rot_3") };
    for (const TCHAR* Name : Names) Header += FString::Printf(TEXT("property float %s\n"), Name);
    Header += TEXT("end_header\n");
    FTCHARToUTF8 Encoded(*Header);
    TArray<uint8> Buffer;
    Buffer.Append(reinterpret_cast<const uint8*>(Encoded.Get()), Encoded.Length());
    const float Values[] = { 1.f, 2.f, 3.f, .2f, .3f, .4f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f };
    Buffer.Append(reinterpret_cast<const uint8*>(Values), sizeof(Values));
    if (!TestTrue(TEXT("Write fixture"), FFileHelper::SaveArrayToFile(Buffer, *Filename))) return false;
    TArray<FGaussianSplatData> Splats;
    FString Error;
    int32 SHBands = -1;
    const bool bLoaded = FPLYFileReader::ReadPLYFile(Filename, Splats, Error, &SHBands);
    IFileManager::Get().Delete(*Filename);
    if (!TestTrue(FString::Printf(TEXT("Read exported PLY: %s"), *Error), bLoaded) ||
        !TestEqual(TEXT("Point count"), Splats.Num(), 1)) return false;
    TestEqual(TEXT("SH bands"), SHBands, 0);
    TestTrue(TEXT("Coordinate transform"), Splats[0].Position.Equals(FVector3f(300.f, 100.f, -200.f), 1.e-4f));
    TestTrue(TEXT("Opacity sigmoid"), FMath::IsNearlyEqual(Splats[0].Opacity, .5f));
    TestTrue(TEXT("SH DC channels"), Splats[0].SH_DC.Equals(FVector3f(.2f, .3f, .4f), 1.e-5f));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAdaShareGSNativeBitstreamTest, "AdaShareGS.Bridge.NativeBitstreamMatchesReference",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAdaShareGSNativeBitstreamTest::RunTest(const FString& Parameters)
{
    const FString StreamDir = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("My4DGS/flame_steak_baseline_300"));
    if (!FAdaShareGSStreamDecoder::IsBitstreamDirectory(StreamDir))
    {
        AddWarning(TEXT("Flame Steak compressed bitstream folder is missing; native decoder test was skipped."));
        return true;
    }

    FAdaShareGSStreamDecoder Decoder;
    FString Error;
    const double OpenStart = FPlatformTime::Seconds();
    if (!TestTrue(TEXT("Open AdaShareGS bitstream"), Decoder.Open(StreamDir, Error)))
    {
        AddError(Error);
        return false;
    }
    const double OpenMs = (FPlatformTime::Seconds() - OpenStart) * 1000.0;
    AddInfo(FString::Printf(TEXT("Opened native bitstream in %.1f ms (frames %d..%d, splats=%d, SHBands=%d)"),
        OpenMs, Decoder.GetFirstFrame(), Decoder.GetLastFrame(), Decoder.GetSplatCount(), Decoder.GetSHBands()));

    TestEqual(TEXT("First frame"), Decoder.GetFirstFrame(), 0);
    TestTrue(TEXT("Last frame >= 10"), Decoder.GetLastFrame() >= 10);
    TestEqual(TEXT("SH bands"), Decoder.GetSHBands(), 1);

    const int32 FramesToCheck = FMath::Min(10, Decoder.GetLastFrame());
    double TotalStepMs = 0.0;
    double TotalPackMs = 0.0;
    FGaussianDynamicFrameData Frame1Dynamic;
    TArray<float> Frame1XYZ, Frame1Rot, Frame1LogScale, Frame1Opacity, Frame1SHDC, Frame1SHRest;

    for (int32 Frame = 1; Frame <= FramesToCheck; ++Frame)
    {
        Error.Reset();
        const double StepStart = FPlatformTime::Seconds();
        if (!TestTrue(FString::Printf(TEXT("Step frame %d"), Frame), Decoder.StepNextFrame(Error)))
        {
            AddError(Error);
            return false;
        }
        TotalStepMs += (FPlatformTime::Seconds() - StepStart) * 1000.0;

        const double PackStart = FPlatformTime::Seconds();
        FGaussianDynamicFrameData DynFrame;
        Decoder.BuildDynamicFrame(DynFrame);
        TotalPackMs += (FPlatformTime::Seconds() - PackStart) * 1000.0;

        if (Frame == 1)
        {
            Frame1Dynamic = MoveTemp(DynFrame);
            Frame1XYZ = Decoder.GetRawXYZ();
            Frame1Rot = Decoder.GetRawRotation();
            Frame1LogScale = Decoder.GetRawLogScale();
            Frame1Opacity = Decoder.GetRawOpacity();
            Frame1SHDC = Decoder.GetRawSHDC();
            Frame1SHRest = Decoder.GetRawSHRest();
        }
    }

    const double AvgStepMs = TotalStepMs / FramesToCheck;
    const double AvgPackMs = TotalPackMs / FramesToCheck;
    const double AvgTotalMs = AvgStepMs + AvgPackMs;
    const FAdaShareGSStreamDecoder::FStepProfile& P = Decoder.GetLastStepProfile();
    AddInfo(FString::Printf(TEXT("Native decode avg over %d frames: step=%.2f ms, pack=%.2f ms, total=%.2f ms (%.1f FPS max)"),
        FramesToCheck, AvgStepMs, AvgPackMs, AvgTotalMs, 1000.0 / FMath::Max(AvgTotalMs, 0.001)));
    AddInfo(FString::Printf(TEXT("Last frame profile: read=%.2f ms, motionDecomp=%.2f ms, route=%.2f ms (%d pts), motionApply=%.2f ms, opacity=%.2f ms, fullattr=%.2f ms, regfull=%.2f ms"),
        P.ReadMs, P.MotionDecompMs, P.RouteMs, P.ReroutedCount, P.MotionApplyMs, P.OpacityMs, P.FullAttrMs, P.RegFullMs));

    // Numerically verify Frame 1 against the Linux PyTorch reference NPZ (accounts for Windows vs Linux libm 1-ULP sinf difference)
    const FString RefFrame1Npz = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("My4DGS/flame_steak_linux_frame1.npz"));
    if (FPaths::FileExists(RefFrame1Npz))
    {
        TMap<FString, FAdaShareGSNpyArray> RefArrays;
        Error.Reset();
        if (TestTrue(TEXT("Load reference Linux frame1 NPZ"), AdaShareGSNpz::LoadNpzFile(RefFrame1Npz, RefArrays, Error)))
        {
            auto CheckMaxDiff = [&](const TCHAR* Name, const TArray<float>& Actual, float Tolerance) -> bool
            {
                const FAdaShareGSNpyArray* Ref = RefArrays.Find(Name);
                if (!TestTrue(FString::Printf(TEXT("Ref has '%s'"), Name), Ref != nullptr && Ref->IsFloat32() && Ref->NumElements() == Actual.Num()))
                {
                    return false;
                }
                const float* RefPtr = Ref->AsFloat32();
                float MaxDiff = 0.0f;
                int32 DiffCount = 0;
                for (int32 i = 0; i < Actual.Num(); ++i)
                {
                    const float D = FMath::Abs(Actual[i] - RefPtr[i]);
                    if (D > 0.0f) ++DiffCount;
                    if (D > MaxDiff) MaxDiff = D;
                }
                AddInfo(FString::Printf(TEXT("Frame 1 '%s' vs Linux ref: maxDiff=%.9g, diffElems=%d/%d"), Name, MaxDiff, DiffCount, Actual.Num()));
                return TestTrue(FString::Printf(TEXT("Frame 1 '%s' within tolerance %.1e (actual %.9g)"), Name, Tolerance, MaxDiff), MaxDiff <= Tolerance);
            };

            CheckMaxDiff(TEXT("xyz"), Frame1XYZ, 1e-6f);
            CheckMaxDiff(TEXT("rotation"), Frame1Rot, 1e-5f);
            CheckMaxDiff(TEXT("logscale"), Frame1LogScale, 1e-6f);
            CheckMaxDiff(TEXT("opacity"), Frame1Opacity, 1e-6f);
            CheckMaxDiff(TEXT("sh_dc"), Frame1SHDC, 1e-6f);
            CheckMaxDiff(TEXT("sh_rest"), Frame1SHRest, 1e-6f);
        }
    }

    // Verify fast loop reset back to frame 0 + re-step frame 1 is bit-identical
    Decoder.ResetToInitialFrame();
    TestEqual(TEXT("Reset frame index"), Decoder.GetCurrentFrame(), 0);
    Error.Reset();
    if (!TestTrue(TEXT("Re-step frame 1 after reset"), Decoder.StepNextFrame(Error)))
    {
        AddError(Error);
        return false;
    }
    FGaussianDynamicFrameData ReStepDyn;
    Decoder.BuildDynamicFrame(ReStepDyn);
    TestTrue(TEXT("Re-step frame 1 matches first pass byte-for-byte"),
        ReStepDyn.FloatSplatData.Num() == Frame1Dynamic.FloatSplatData.Num() &&
        FMemory::Memcmp(ReStepDyn.FloatSplatData.GetData(), Frame1Dynamic.FloatSplatData.GetData(), Frame1Dynamic.FloatSplatData.Num()) == 0 &&
        ReStepDyn.SHData.Num() == Frame1Dynamic.SHData.Num() &&
        FMemory::Memcmp(ReStepDyn.SHData.GetData(), Frame1Dynamic.SHData.GetData(), Frame1Dynamic.SHData.Num()) == 0);

    return true;
}
#endif
