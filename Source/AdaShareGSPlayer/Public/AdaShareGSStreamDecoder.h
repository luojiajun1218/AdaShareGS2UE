#pragma once

#include "CoreMinimal.h"
#include "GaussianDataTypes.h"

/**
 * Native C++ sequential decoder for AdaShareGS compressed 4DGS streams
 * (reference_frame0.npz + motion_NNN.bin + opacity_NNN.bin + fullattr_NNN.bin + regfull_NNN.bin + optional birth_NNN.bin).
 *
 * Keeps a cached Frame-0 snapshot in memory so looping back to the start of the sequence
 * requires zero disk I/O or NPZ decompression, and converts each decoded frame directly
 * into a GPU-ready FGaussianDynamicFrameData (lossless float32 splats + Float16 SH).
 */
class ADASHAREGSPLAYER_API FAdaShareGSStreamDecoder
{
public:
	/** Returns true if Folder looks like a AdaShareGS compressed stream directory (contains reference_frame0.npz). */
	static bool IsBitstreamDirectory(const FString& Folder);

	/** Open a stream directory, load reference_frame0.npz, and discover available frame bounds. */
	bool Open(const FString& StreamDirectory, FString& OutError);

	/** Reset the decoder state to the cached initial (reference) frame without re-reading disk. */
	void ResetToInitialFrame();

	/** Advance or seek to TargetFrame (sequentially decoding any intermediate frames if needed). */
	bool SeekToFrame(int32 TargetFrame, FString& OutError);

	/** Advance by one frame from CurrentFrame to CurrentFrame + 1. */
	bool StepNextFrame(FString& OutError);

	/** Convert the current decoded raw state directly into a GPU-ready dynamic frame. */
	void BuildDynamicFrame(FGaussianDynamicFrameData& OutFrame) const;

	/** Compute the exact SHA-256 hex digest of the current raw state (matches manifest raw_state_sha256). */
	FString ComputeRawStateDigestHex() const;

	/** Compute the exact SHA-256 hex digest of the current motion state (matches manifest decoded_state_sha256). */
	FString ComputeDecodedStateDigestHex() const;

	bool IsOpen() const { return bIsOpen; }
	int32 GetFirstFrame() const { return FirstFrame; }
	int32 GetLastFrame() const { return LastFrame; }
	int32 GetCurrentFrame() const { return State.FrameIndex; }
	int32 GetSplatCount() const { return State.SplatCount; }
	int32 GetSHBands() const { return SHBands; }
	const FString& GetStreamDirectory() const { return Directory; }

	/** Raw state accessors (primarily for unit tests). */
	const TArray<float>& GetRawXYZ() const { return State.XYZ; }
	const TArray<float>& GetRawRotation() const { return State.Rotation; }
	const TArray<float>& GetRawLogScale() const { return State.LogScale; }
	const TArray<float>& GetRawOpacity() const { return State.Opacity; }
	const TArray<float>& GetRawSHDC() const { return State.SHDC; }
	const TArray<float>& GetRawSHRest() const { return State.SHRest; }

	/** Last StepNextFrame stage timings (milliseconds) for diagnostics. */
	struct FStepProfile
	{
		double ReadMs = 0.0;
		double MotionDecompMs = 0.0;
		double RouteMs = 0.0;
		double MotionApplyMs = 0.0;
		double OpacityMs = 0.0;
		double FullAttrMs = 0.0;
		double RegFullMs = 0.0;
		int32 ReroutedCount = 0;
	};
	const FStepProfile& GetLastStepProfile() const { return LastProfile; }

private:
	struct FStreamState
	{
		int32 FrameIndex = 0;
		int32 SplatCount = 0;
		int32 RestCoeffs = 0;

		// Raw unactivated 3DGS attributes (PLY coordinates/meters)
		TArray<float> XYZ;       // [N * 3]
		TArray<float> Rotation;  // [N * 4] (w, x, y, z)
		TArray<float> LogScale;  // [N * 3]
		TArray<float> Opacity;   // [N]
		TArray<float> SHDC;      // [N * 3]
		TArray<float> SHRest;    // [N * Rest * 3]

		// Motion topology & spatial routing state
		TArray<int64> Parents;   // [R]
		TArray<int64> Owner;     // [N]
		TArray<int64> Paths;     // [N * Depth] (empty if non-spatial)
		TArray<uint8> Opened;    // [R] (bool per node)
		TArray<uint8> DirtyXYZ;  // [N] (1 if XYZ changed since Paths was computed)
		int32 SpatialDepth = 0;
	};

	// Immutable reference routing tables loaded once from reference_frame0.npz
	bool bHasSpatialCenters = false;
	TArray<float> SpatialCenters;     // [SplitCount * 3]
	bool bHasSupportBall = false;
	double SupportBall[4] = { 0.0, 0.0, 0.0, 0.0 };
	TArray<float> SpatialLeafCenters; // [NumLeaves * 3]
	TArray<int64> SpatialLeafNodes;   // [NumLeaves]

	FString Directory;
	bool bIsOpen = false;
	int32 FirstFrame = 0;
	int32 LastFrame = 0;
	int32 SHBands = 0;

	FStreamState InitialState;
	FStreamState State;
	FStepProfile LastProfile;

	struct FCachedFramePackets
	{
		bool bOpacityBeforeBirths = true;
		bool bHasOpacity = false;
		bool bHasFullAttr = false;
		bool bHasRegFull = false;
		TArray<uint8> Motion;
		TArray<uint8> Opacity;
		TArray<uint8> FullAttr;
		TArray<uint8> RegFull;
		TArray<uint8> Birth;
		bool bBirthLoaded = false;
	};
	TMap<int32, FCachedFramePackets> FramePacketCache;
	int64 CachedPacketBytesTotal = 0;
	static constexpr int64 MaxPacketCacheBytes = 128ll * 1024ll * 1024ll;

	// Internal helpers
	void SpatialRoute(const float* PointsXYZ, int32 Count, int32 Depth, TArray<int64>& OutPaths, const uint8* DirtyMask = nullptr) const;
	static void SpatialOwner(const TArray<int64>& InPaths, int32 Count, int32 Depth, const TArray<uint8>& InOpened, TArray<int64>& OutOwner);

	bool DecodeMotionPacket(
		const TArray<uint8>& Packet,
		int32 ExpectedFrame,
		int32& OutOldCount,
		int32& OutBirthCount,
		TArray<int64>& OutSurvivorRows,
		TArray<int64>& OutBirthSources,
		TArray<float>& OutBirthXYZ,
		TArray<float>& OutBirthRotation,
		FString& OutError);

	bool DecodeOpacityPacket(
		const uint8* Data,
		int64 Size,
		int32 ExpectedFrame,
		int32 ExpectedCount,
		float* InOutLogits,
		FString& OutError) const;

	bool DecodeFullAttrPacket(
		const uint8* Data,
		int64 Size,
		int32 ExpectedFrame,
		int32 ExpectedCount,
		int32 ExpectedRest,
		float* InOutLogScale,
		float* InOutSHDC,
		float* InOutSHRest,
		FString& OutError) const;

	bool DecodeRegionalFullPacket(
		const TArray<uint8>& Packet,
		int32 ExpectedFrame,
		int32 OldCount,
		FString& OutError);

	bool DecodeBirthPacket(
		const TArray<uint8>& Packet,
		int32 OldCount,
		int32 BirthCount,
		const TArray<int64>& BirthSources,
		const TArray<float>& BirthXYZ,
		const TArray<float>& BirthRotation,
		FString& OutError);
};
