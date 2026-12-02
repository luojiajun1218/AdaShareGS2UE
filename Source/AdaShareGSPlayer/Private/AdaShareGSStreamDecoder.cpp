#include "AdaShareGSStreamDecoder.h"
#include "AdaShareGSLzma.h"
#include "AdaShareGSNpzReader.h"
#include "Async/ParallelFor.h"
#include "Dom/JsonObject.h"
#include "HAL/FileManager.h"
#include "Math/Float16.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include <cmath>

namespace
{
	struct FByteCursor
	{
		const uint8* Data = nullptr;
		int64 Size = 0;
		int64 Pos = 0;

		int64 Remaining() const { return Size - Pos; }

		bool Take(int64 Count, const uint8*& OutPtr)
		{
			if (Count < 0 || Pos + Count > Size) return false;
			OutPtr = Data + Pos;
			Pos += Count;
			return true;
		}

		bool ReadU8(uint8& Out)
		{
			if (Pos >= Size) return false;
			Out = Data[Pos++];
			return true;
		}

		bool ReadU32LE(uint32& Out)
		{
			const uint8* P = nullptr;
			if (!Take(4, P)) return false;
			Out = static_cast<uint32>(P[0]) | (static_cast<uint32>(P[1]) << 8) |
			      (static_cast<uint32>(P[2]) << 16) | (static_cast<uint32>(P[3]) << 24);
			return true;
		}

		bool ReadI16LE(int16& Out)
		{
			const uint8* P = nullptr;
			if (!Take(2, P)) return false;
			const uint16 U = static_cast<uint16>(P[0]) | (static_cast<uint16>(P[1]) << 8);
			Out = static_cast<int16>(U);
			return true;
		}

		bool ReadF32LE(float& Out)
		{
			const uint8* P = nullptr;
			if (!Take(4, P)) return false;
			FMemory::Memcpy(&Out, P, 4);
			return true;
		}

		bool ReadF64LE(double& Out)
		{
			const uint8* P = nullptr;
			if (!Take(8, P)) return false;
			FMemory::Memcpy(&Out, P, 8);
			return true;
		}

		bool ReadVarintU32(uint32& Out)
		{
			uint64 Value = 0;
			for (int32 Shift = 0; Shift < 35; Shift += 7)
			{
				if (Pos >= Size) return false;
				const uint8 Byte = Data[Pos++];
				Value |= static_cast<uint64>(Byte & 0x7Fu) << Shift;
				if (Byte < 128u)
				{
					if (Value > 0xFFFFFFFFull) return false;
					Out = static_cast<uint32>(Value);
					return true;
				}
			}
			return false;
		}

		bool ReadVarintU64(uint64& Out)
		{
			uint64 Value = 0;
			for (int32 Shift = 0; Shift < 70; Shift += 7)
			{
				if (Pos >= Size) return false;
				const uint8 Byte = Data[Pos++];
				Value |= static_cast<uint64>(Byte & 0x7Fu) << Shift;
				if (Byte < 128u)
				{
					Out = Value;
					return true;
				}
			}
			return false;
		}
	};

	FORCEINLINE int32 ZigZagDecodeI32(uint32 Symbol)
	{
		return static_cast<int32>((Symbol >> 1) ^ (0u - (Symbol & 1u)));
	}

	FORCEINLINE int16 ZigZagDecodeI16(uint32 Symbol)
	{
		return static_cast<int16>((Symbol >> 1) ^ (0u - (Symbol & 1u)));
	}

	FORCEINLINE bool MagicEquals(const uint8* Ptr, const char Magic[4])
	{
		return Ptr[0] == static_cast<uint8>(Magic[0]) &&
		       Ptr[1] == static_cast<uint8>(Magic[1]) &&
		       Ptr[2] == static_cast<uint8>(Magic[2]) &&
		       Ptr[3] == static_cast<uint8>(Magic[3]);
	}

	// Matches rigid_residual_tree.py: rotation_vector_quaternion + quaternion_multiply (w, x, y, z)
	FORCEINLINE void ApplyRotVecToQuat(const float Rv[3], const float InQ[4], float OutQ[4])
	{
		if (Rv[0] == 0.0f && Rv[1] == 0.0f && Rv[2] == 0.0f)
		{
			OutQ[0] = InQ[0];
			OutQ[1] = InQ[1];
			OutQ[2] = InQ[2];
			OutQ[3] = InQ[3];
			return;
		}
		const float Angle = std::sqrt(Rv[0] * Rv[0] + Rv[1] * Rv[1] + Rv[2] * Rv[2]);
		const float HalfAngle = 0.5f * Angle;
		const float Scale = (Angle > 1e-6f)
			? (std::sin(HalfAngle) / Angle)
			: (0.5f - (Angle * Angle) / 48.0f);
		const float Aw = std::cos(HalfAngle);
		const float Ax = Rv[0] * Scale;
		const float Ay = Rv[1] * Scale;
		const float Az = Rv[2] * Scale;

		const float Bw = InQ[0];
		const float Bx = InQ[1];
		const float By = InQ[2];
		const float Bz = InQ[3];

		OutQ[0] = Aw * Bw - (Ax * Bx + Ay * By + Az * Bz);
		OutQ[1] = Aw * Bx + Bw * Ax + (Ay * Bz - Az * By);
		OutQ[2] = Aw * By + Bw * Ay + (Az * Bx - Ax * Bz);
		OutQ[3] = Aw * Bz + Bw * Az + (Ax * By - Ay * Bx);
	}

	// Matches frame_stream_format.py: canonical_alpha_logits (OPD2 / OPD3 saturated / OPD4)
	FORCEINLINE float ApplyAlphaOpacityStep(float Logit, int16 Symbol, float Step)
	{
		const double Val = static_cast<double>(Logit);
		const double ExpNegAbs = std::exp(-std::abs(Val));
		const float Alpha = static_cast<float>(Val >= 0.0 ? (1.0 / (1.0 + ExpNegAbs)) : (ExpNegAbs / (1.0 + ExpNegAbs)));
		const float Target = FMath::Clamp(Alpha + static_cast<float>(Symbol) * Step, 0.0f, 1.0f);
		if (Target <= 0.0f) return -100.0f;
		if (Target >= 1.0f) return 100.0f;
		const double Mid = static_cast<double>(Target);
		return static_cast<float>(std::log(Mid) - std::log1p(-Mid));
	}

	// Unpack planar envelope (SVI1/SVZ1/SVX1 or OVI1/OVZ1/OVX1)
	bool UnpackPlanarEnvelope(
		const uint8* Data,
		int64 Size,
		const char RawMagic[4],
		const char ZlibMagic[4],
		const char XzMagic[4],
		int64 MaxRawBytes,
		TArray<uint8>& OutLayout,
		uint32& OutRawLength,
		FString& OutError)
	{
		FByteCursor Cur{ Data, Size, 0 };
		const uint8* Magic = nullptr;
		if (!Cur.Take(4, Magic))
		{
			OutError = TEXT("Truncated planar envelope");
			return false;
		}
		int32 Mode = -1;
		if (MagicEquals(Magic, RawMagic)) Mode = 0;
		else if (MagicEquals(Magic, ZlibMagic)) Mode = 1;
		else if (MagicEquals(Magic, XzMagic)) Mode = 2;
		else
		{
			OutError = TEXT("Unsupported planar envelope magic");
			return false;
		}

		uint32 RawLen = 0, LayoutLen = 0;
		if (!Cur.ReadVarintU32(RawLen) || !Cur.ReadVarintU32(LayoutLen))
		{
			OutError = TEXT("Corrupt planar envelope length");
			return false;
		}
		if (RawLen == 0 || static_cast<int64>(RawLen) > MaxRawBytes ||
			LayoutLen == 0 || static_cast<int64>(LayoutLen) > 2ll * RawLen + 8)
		{
			OutError = TEXT("Invalid planar envelope dimensions");
			return false;
		}
		OutRawLength = RawLen;

		const uint8* Payload = Cur.Data + Cur.Pos;
		const int64 PayloadLen = Cur.Remaining();
		if (Mode == 0)
		{
			if (PayloadLen != static_cast<int64>(LayoutLen))
			{
				OutError = TEXT("Raw planar envelope length mismatch");
				return false;
			}
			OutLayout.SetNumUninitialized(static_cast<int32>(LayoutLen));
			FMemory::Memcpy(OutLayout.GetData(), Payload, LayoutLen);
			return true;
		}
		if (Mode == 1)
		{
			return AdaShareGSCompression::DecompressZlib(Payload, PayloadLen, LayoutLen, OutLayout, OutError);
		}
		return AdaShareGSCompression::DecompressXZ(Payload, PayloadLen, LayoutLen, OutLayout, OutError);
	}

	// Read planar sparse motion block (regions or points): gaps + flags + planar int16 T + planar int16 R
	bool ReadPlanarSparseMotion(
		FByteCursor& Cur,
		int32 Limit,
		TArray<int32>& OutTRows,
		TArray<int16>& OutTValues,
		TArray<int32>& OutRRows,
		TArray<int16>& OutRValues,
		FString& OutError)
	{
		OutTRows.Reset();
		OutTValues.Reset();
		OutRRows.Reset();
		OutRValues.Reset();

		uint32 BlockCount = 0;
		if (!Cur.ReadVarintU32(BlockCount) || static_cast<int32>(BlockCount) > Limit)
		{
			OutError = TEXT("Invalid planar sparse motion block count");
			return false;
		}
		if (BlockCount == 0)
		{
			return true;
		}

		TArray<int32> Rows;
		Rows.SetNumUninitialized(static_cast<int32>(BlockCount));
		int64 Prev = -1;
		for (uint32 i = 0; i < BlockCount; ++i)
		{
			uint32 Gap = 0;
			if (!Cur.ReadVarintU32(Gap) || Gap == 0)
			{
				OutError = TEXT("Invalid sparse motion gap");
				return false;
			}
			Prev += static_cast<int64>(Gap);
			if (Prev >= Limit)
			{
				OutError = TEXT("Sparse motion row out of bounds");
				return false;
			}
			Rows[i] = static_cast<int32>(Prev);
		}

		const uint8* Flags = nullptr;
		if (!Cur.Take(BlockCount, Flags))
		{
			OutError = TEXT("Truncated sparse motion flags");
			return false;
		}

		int32 ActiveT = 0;
		int32 ActiveR = 0;
		for (uint32 i = 0; i < BlockCount; ++i)
		{
			if (Flags[i] < 1 || Flags[i] > 3)
			{
				OutError = TEXT("Invalid sparse motion block flag");
				return false;
			}
			if (Flags[i] & 1) ++ActiveT;
			if (Flags[i] & 2) ++ActiveR;
		}

		OutTRows.Reserve(ActiveT);
		OutRRows.Reserve(ActiveR);
		for (uint32 i = 0; i < BlockCount; ++i)
		{
			if (Flags[i] & 1) OutTRows.Add(Rows[i]);
			if (Flags[i] & 2) OutRRows.Add(Rows[i]);
		}

		// Planar by component: all X, then all Y, then all Z -> store row-major [idx * 3 + comp]
		auto ReadPlanarVec3 = [&](int32 Count, TArray<int16>& OutVec) -> bool
		{
			OutVec.SetNumUninitialized(Count * 3);
			for (int32 Comp = 0; Comp < 3; ++Comp)
			{
				for (int32 i = 0; i < Count; ++i)
				{
					uint32 Sym = 0;
					if (!Cur.ReadVarintU32(Sym) || Sym > 65535u)
					{
						OutError = TEXT("Invalid sparse motion zigzag int16 symbol");
						return false;
					}
					OutVec[i * 3 + Comp] = ZigZagDecodeI16(Sym);
				}
			}
			return true;
		};

		if (!ReadPlanarVec3(ActiveT, OutTValues) || !ReadPlanarVec3(ActiveR, OutRValues))
		{
			return false;
		}
		return true;
	}

	// Read raw interleaved sparse motion block (for non-planar SPG*/SPC*/SPL* packets)
	bool ReadRawSparseMotion(
		FByteCursor& Cur,
		int32 Limit,
		bool bDeltaRows,
		TArray<int32>& OutTRows,
		TArray<int16>& OutTValues,
		TArray<int32>& OutRRows,
		TArray<int16>& OutRValues,
		FString& OutError)
	{
		OutTRows.Reset();
		OutTValues.Reset();
		OutRRows.Reset();
		OutRValues.Reset();

		uint32 BlockCount = 0;
		if (!Cur.ReadVarintU32(BlockCount) || static_cast<int32>(BlockCount) > Limit)
		{
			OutError = TEXT("Invalid raw sparse motion block count");
			return false;
		}
		int64 Last = -1;
		for (uint32 i = 0; i < BlockCount; ++i)
		{
			uint32 Val = 0;
			uint8 Flags = 0;
			if (!Cur.ReadVarintU32(Val) || !Cur.ReadU8(Flags))
			{
				OutError = TEXT("Truncated raw sparse motion entry");
				return false;
			}
			if (bDeltaRows && Val < 1)
			{
				OutError = TEXT("Non-positive sparse row gap");
				return false;
			}
			const int64 Row = bDeltaRows ? (Last + static_cast<int64>(Val)) : static_cast<int64>(Val);
			if (Row <= Last || Row >= Limit || Flags < 1 || Flags > 3)
			{
				OutError = TEXT("Invalid raw sparse motion row or flag");
				return false;
			}
			Last = Row;
			if (Flags & 1)
			{
				int16 V[3];
				if (!Cur.ReadI16LE(V[0]) || !Cur.ReadI16LE(V[1]) || !Cur.ReadI16LE(V[2]))
				{
					OutError = TEXT("Truncated raw translation values");
					return false;
				}
				OutTRows.Add(static_cast<int32>(Row));
				OutTValues.Add(V[0]);
				OutTValues.Add(V[1]);
				OutTValues.Add(V[2]);
			}
			if (Flags & 2)
			{
				int16 V[3];
				if (!Cur.ReadI16LE(V[0]) || !Cur.ReadI16LE(V[1]) || !Cur.ReadI16LE(V[2]))
				{
					OutError = TEXT("Truncated raw rotation values");
					return false;
				}
				OutRRows.Add(static_cast<int32>(Row));
				OutRValues.Add(V[0]);
				OutRValues.Add(V[1]);
				OutRValues.Add(V[2]);
			}
		}
		return true;
	}

	// Format shape string matching Python's str(tuple(tensor.shape))
	FString FormatPythonShape(const TArray<int64>& Shape)
	{
		if (Shape.Num() == 1)
		{
			return FString::Printf(TEXT("(%lld,)"), Shape[0]);
		}
		FString S = TEXT("(");
		for (int32 i = 0; i < Shape.Num(); ++i)
		{
			if (i > 0) S += TEXT(", ");
			S += FString::Printf(TEXT("%lld"), Shape[i]);
		}
		S += TEXT(")");
		return S;
	}

	void HashAscii(AdaShareGSCompression::FSHA256Hasher& Hasher, const FString& Str)
	{
		FTCHARToUTF8 Conv(*Str);
		Hasher.Update(Conv.Get(), Conv.Length());
	}
}

bool FAdaShareGSStreamDecoder::IsBitstreamDirectory(const FString& Folder)
{
	if (Folder.IsEmpty()) return false;
	return FPaths::FileExists(FPaths::Combine(Folder, TEXT("reference_frame0.npz")));
}

bool FAdaShareGSStreamDecoder::Open(const FString& StreamDirectory, FString& OutError)
{
	bIsOpen = false;
	Directory = StreamDirectory;
	FramePacketCache.Reset();
	CachedPacketBytesTotal = 0;

	const FString RefPath = FPaths::Combine(StreamDirectory, TEXT("reference_frame0.npz"));
	if (!FPaths::FileExists(RefPath))
	{
		OutError = FString::Printf(TEXT("Missing reference_frame0.npz in %s"), *StreamDirectory);
		return false;
	}

	TMap<FString, FAdaShareGSNpyArray> Arrays;
	if (!AdaShareGSNpz::LoadNpzFile(RefPath, Arrays, OutError))
	{
		return false;
	}

	auto RequireFloat32 = [&](const TCHAR* Name, TArray<float>& OutVec, int32 ExpectedRank, int64 ExpectedRows, int64* OutMidDim = nullptr) -> bool
	{
		const FAdaShareGSNpyArray* Arr = Arrays.Find(Name);
		if (!Arr || !Arr->IsFloat32() || Arr->Shape.Num() != ExpectedRank)
		{
			OutError = FString::Printf(TEXT("reference_frame0.npz missing or invalid float32 array '%s'"), Name);
			return false;
		}
		if (ExpectedRows >= 0 && Arr->Shape[0] != ExpectedRows)
		{
			OutError = FString::Printf(TEXT("Array '%s' row count mismatch"), Name);
			return false;
		}
		if (OutMidDim && ExpectedRank >= 2)
		{
			*OutMidDim = Arr->Shape[1];
		}
		const int64 Count = Arr->NumElements();
		OutVec.SetNumUninitialized(static_cast<int32>(Count));
		if (Count > 0)
		{
			FMemory::Memcpy(OutVec.GetData(), Arr->Data.GetData(), static_cast<size_t>(Count) * sizeof(float));
		}
		return true;
	};

	FStreamState Init;
	const FAdaShareGSNpyArray* FrameIndexArr = Arrays.Find(TEXT("frame_index"));
	int64 FrameIndex64 = 0;
	if (!FrameIndexArr || !FrameIndexArr->ReadScalarInt64(FrameIndex64) || FrameIndex64 < 0 || FrameIndex64 > MAX_int32)
	{
		OutError = TEXT("reference_frame0.npz missing valid 'frame_index'");
		return false;
	}
	Init.FrameIndex = static_cast<int32>(FrameIndex64);

	const FAdaShareGSNpyArray* XyzArr = Arrays.Find(TEXT("xyz"));
	if (!XyzArr || !XyzArr->IsFloat32() || XyzArr->Shape.Num() != 2 || XyzArr->Shape[1] != 3 || XyzArr->Shape[0] <= 0)
	{
		OutError = TEXT("reference_frame0.npz has invalid 'xyz' array");
		return false;
	}
	Init.SplatCount = static_cast<int32>(XyzArr->Shape[0]);

	int64 RestCoeffs64 = 0;
	if (!RequireFloat32(TEXT("xyz"), Init.XYZ, 2, Init.SplatCount) ||
		!RequireFloat32(TEXT("rotation"), Init.Rotation, 2, Init.SplatCount) ||
		!RequireFloat32(TEXT("logscale"), Init.LogScale, 2, Init.SplatCount) ||
		!RequireFloat32(TEXT("opacity"), Init.Opacity, 2, Init.SplatCount) ||
		!RequireFloat32(TEXT("sh_dc"), Init.SHDC, 3, Init.SplatCount) ||
		!RequireFloat32(TEXT("sh_rest"), Init.SHRest, 3, Init.SplatCount, &RestCoeffs64))
	{
		return false;
	}

	if (RestCoeffs64 == 0) SHBands = 0;
	else if (RestCoeffs64 == 3) SHBands = 1;
	else if (RestCoeffs64 == 8) SHBands = 2;
	else if (RestCoeffs64 == 15) SHBands = 3;
	else
	{
		OutError = FString::Printf(TEXT("Unsupported sh_rest coefficient count %lld"), RestCoeffs64);
		return false;
	}
	Init.RestCoeffs = static_cast<int32>(RestCoeffs64);

	// Load parents ([R] int64 or int32)
	const FAdaShareGSNpyArray* ParentsArr = Arrays.Find(TEXT("parents"));
	if (!ParentsArr || ParentsArr->Shape.Num() != 1 || ParentsArr->Shape[0] < 1)
	{
		OutError = TEXT("reference_frame0.npz missing valid 'parents'");
		return false;
	}
	const int32 NumRegions = static_cast<int32>(ParentsArr->Shape[0]);
	Init.Parents.SetNumUninitialized(NumRegions);
	if (ParentsArr->IsInt64())
	{
		FMemory::Memcpy(Init.Parents.GetData(), ParentsArr->Data.GetData(), static_cast<size_t>(NumRegions) * sizeof(int64));
	}
	else if (ParentsArr->IsInt32())
	{
		const int32* Src = ParentsArr->AsInt32();
		for (int32 i = 0; i < NumRegions; ++i) Init.Parents[i] = Src[i];
	}
	else
	{
		OutError = TEXT("Unsupported dtype for 'parents'");
		return false;
	}

	// Load optional spatial gate metadata
	bHasSpatialCenters = false;
	SpatialCenters.Reset();
	bHasSupportBall = false;
	SpatialLeafCenters.Reset();
	SpatialLeafNodes.Reset();

	if (const FAdaShareGSNpyArray* OpenArr = Arrays.Find(TEXT("spatial_open")))
	{
		if ((OpenArr->IsBool() || OpenArr->IsUInt8()) && OpenArr->NumElements() == NumRegions)
		{
			Init.Opened.SetNumUninitialized(NumRegions);
			for (int32 i = 0; i < NumRegions; ++i)
			{
				Init.Opened[i] = OpenArr->Data[i] ? 1 : 0;
			}
		}
	}

	if (const FAdaShareGSNpyArray* CentersArr = Arrays.Find(TEXT("spatial_centers")))
	{
		if (CentersArr->IsFloat32() && CentersArr->Shape.Num() == 2 && CentersArr->Shape[1] == 3)
		{
			bHasSpatialCenters = true;
			SpatialCenters.SetNumUninitialized(static_cast<int32>(CentersArr->NumElements()));
			FMemory::Memcpy(SpatialCenters.GetData(), CentersArr->Data.GetData(), SpatialCenters.Num() * sizeof(float));
		}
	}

	if (const FAdaShareGSNpyArray* BallArr = Arrays.Find(TEXT("spatial_support_ball")))
	{
		const FAdaShareGSNpyArray* LeafCentersArr = Arrays.Find(TEXT("spatial_leaf_centers"));
		const FAdaShareGSNpyArray* LeafNodesArr = Arrays.Find(TEXT("spatial_leaf_nodes"));
		if (BallArr->IsFloat64() && BallArr->NumElements() == 4 &&
			LeafCentersArr && LeafCentersArr->IsFloat32() && LeafCentersArr->Shape.Num() == 2 && LeafCentersArr->Shape[1] == 3 &&
			LeafNodesArr && LeafNodesArr->Shape.Num() == 1 && LeafNodesArr->Shape[0] == LeafCentersArr->Shape[0])
		{
			bHasSupportBall = true;
			FMemory::Memcpy(SupportBall, BallArr->Data.GetData(), 4 * sizeof(double));
			SpatialLeafCenters.SetNumUninitialized(static_cast<int32>(LeafCentersArr->NumElements()));
			FMemory::Memcpy(SpatialLeafCenters.GetData(), LeafCentersArr->Data.GetData(), SpatialLeafCenters.Num() * sizeof(float));
			const int32 NumLeaves = static_cast<int32>(LeafNodesArr->Shape[0]);
			SpatialLeafNodes.SetNumUninitialized(NumLeaves);
			if (LeafNodesArr->IsInt64())
			{
				FMemory::Memcpy(SpatialLeafNodes.GetData(), LeafNodesArr->Data.GetData(), NumLeaves * sizeof(int64));
			}
			else if (LeafNodesArr->IsInt32())
			{
				const int32* Src = LeafNodesArr->AsInt32();
				for (int32 i = 0; i < NumLeaves; ++i) SpatialLeafNodes[i] = Src[i];
			}
		}
	}

	// Derive or load spatial_paths and owner
	if (const FAdaShareGSNpyArray* DepthArr = Arrays.Find(TEXT("spatial_derived_depth")))
	{
		int64 Depth64 = 0;
		if (!DepthArr->ReadScalarInt64(Depth64) || Depth64 < 1 || Depth64 > 5 || !bHasSpatialCenters || Init.Opened.Num() != NumRegions)
		{
			OutError = TEXT("Invalid spatial_derived_depth layout in reference_frame0.npz");
			return false;
		}
		Init.SpatialDepth = static_cast<int32>(Depth64);
		SpatialRoute(Init.XYZ.GetData(), Init.SplatCount, Init.SpatialDepth, Init.Paths);
		SpatialOwner(Init.Paths, Init.SplatCount, Init.SpatialDepth, Init.Opened, Init.Owner);
	}
	else
	{
		if (const FAdaShareGSNpyArray* PathsArr = Arrays.Find(TEXT("spatial_paths")))
		{
			if (PathsArr->Shape.Num() == 2 && PathsArr->Shape[0] == Init.SplatCount && PathsArr->IsInt64())
			{
				Init.SpatialDepth = static_cast<int32>(PathsArr->Shape[1]);
				Init.Paths.SetNumUninitialized(static_cast<int32>(PathsArr->NumElements()));
				FMemory::Memcpy(Init.Paths.GetData(), PathsArr->Data.GetData(), Init.Paths.Num() * sizeof(int64));
			}
		}
		if (const FAdaShareGSNpyArray* OwnerArr = Arrays.Find(TEXT("owner")))
		{
			if (OwnerArr->Shape.Num() == 1 && OwnerArr->Shape[0] == Init.SplatCount)
			{
				Init.Owner.SetNumUninitialized(Init.SplatCount);
				if (OwnerArr->IsInt64())
				{
					FMemory::Memcpy(Init.Owner.GetData(), OwnerArr->Data.GetData(), Init.SplatCount * sizeof(int64));
				}
				else if (OwnerArr->IsInt32())
				{
					const int32* Src = OwnerArr->AsInt32();
					for (int32 i = 0; i < Init.SplatCount; ++i) Init.Owner[i] = Src[i];
				}
			}
		}
	}

	if (Init.Owner.Num() != Init.SplatCount)
	{
		OutError = TEXT("reference_frame0.npz has no Gaussian ownership");
		return false;
	}

	// Discover contiguous motion_NNN.bin frames starting at FirstFrame + 1
	FirstFrame = Init.FrameIndex;
	LastFrame = FirstFrame;
	while (FPaths::FileExists(FPaths::Combine(StreamDirectory, FString::Printf(TEXT("motion_%03d.bin"), LastFrame + 1))))
	{
		++LastFrame;
	}

	Init.DirtyXYZ.SetNumZeroed(Init.SplatCount);
	InitialState = MoveTemp(Init);
	State = InitialState;
	bIsOpen = true;
	return true;
}

void FAdaShareGSStreamDecoder::ResetToInitialFrame()
{
	if (bIsOpen)
	{
		State = InitialState;
	}
}

void FAdaShareGSStreamDecoder::SpatialRoute(const float* PointsXYZ, int32 Count, int32 Depth, TArray<int64>& OutPaths, const uint8* DirtyMask) const
{
	if (!DirtyMask || OutPaths.Num() != Count * Depth)
	{
		OutPaths.SetNumUninitialized(Count * Depth);
		DirtyMask = nullptr;
	}
	const float* Planes = SpatialCenters.GetData();

	int64 LevelOffsets[8];
	int64 FirstLeaf = 0;
	{
		int64 Acc = 1;
		for (int32 L = 0; L < Depth; ++L)
		{
			LevelOffsets[L] = Acc;
			Acc += (1ll << (3 * (L + 1)));
		}
		FirstLeaf = LevelOffsets[Depth - 1];
	}

	const int32 NumLeaves = SpatialLeafNodes.Num();
	const float* LeafCenters = SpatialLeafCenters.GetData();
	const int64* LeafNodes = SpatialLeafNodes.GetData();
	const bool bCheckBall = bHasSupportBall && NumLeaves > 0;
	const double BallX = SupportBall[0];
	const double BallY = SupportBall[1];
	const double BallZ = SupportBall[2];
	const double BallR = SupportBall[3];

	constexpr int32 BatchSize = 2048;
	const int32 BatchCount = FMath::DivideAndRoundUp(Count, BatchSize);

	ParallelFor(BatchCount, [&](int32 Batch)
	{
		const int32 Start = Batch * BatchSize;
		const int32 End = FMath::Min(Start + BatchSize, Count);
		for (int32 i = Start; i < End; ++i)
		{
			if (DirtyMask && DirtyMask[i] == 0)
			{
				continue;
			}
			const float Px = PointsXYZ[i * 3 + 0];
			const float Py = PointsXYZ[i * 3 + 1];
			const float Pz = PointsXYZ[i * 3 + 2];

			int64* DstPath = OutPaths.GetData() + static_cast<int64>(i) * Depth;

			bool bFar = false;
			if (bCheckBall)
			{
				const double Dx = static_cast<double>(Px) - BallX;
				const double Dy = static_cast<double>(Py) - BallY;
				const double Dz = static_cast<double>(Pz) - BallZ;
				bFar = (std::sqrt(Dx * Dx + Dy * Dy + Dz * Dz) > BallR);
			}

			if (bFar)
			{
				const double Qx = static_cast<double>(Px);
				const double Qy = static_cast<double>(Py);
				const double Qz = static_cast<double>(Pz);
				double BestDistSq = TNumericLimits<double>::Max();
				int32 BestIdx = 0;
				for (int32 j = 0; j < NumLeaves; ++j)
				{
					const double Dx = Qx - static_cast<double>(LeafCenters[j * 3 + 0]);
					const double Dy = Qy - static_cast<double>(LeafCenters[j * 3 + 1]);
					const double Dz = Qz - static_cast<double>(LeafCenters[j * 3 + 2]);
					const double DistSq = Dx * Dx + Dy * Dy + Dz * Dz;
					if (DistSq < BestDistSq)
					{
						BestDistSq = DistSq;
						BestIdx = j;
					}
				}
				const int64 NearestCode = LeafNodes[BestIdx] - FirstLeaf;
				for (int32 L = 0; L < Depth; ++L)
				{
					DstPath[L] = LevelOffsets[L] + (NearestCode >> (3 * (Depth - 1 - L)));
				}
			}
			else
			{
				int64 Parent = 0;
				int64 Code = 0;
				for (int32 L = 0; L < Depth; ++L)
				{
					const float* Plane = Planes + Parent * 3;
					const int64 Octant =
						(Px >= Plane[0] ? 1ll : 0ll) +
						(Py >= Plane[1] ? 2ll : 0ll) +
						(Pz >= Plane[2] ? 4ll : 0ll);
					Code = (Code << 3) + Octant;
					Parent = LevelOffsets[L] + Code;
					DstPath[L] = Parent;
				}
			}
		}
	}, EParallelForFlags::BackgroundPriority);
}

void FAdaShareGSStreamDecoder::SpatialOwner(const TArray<int64>& InPaths, int32 Count, int32 Depth, const TArray<uint8>& InOpened, TArray<int64>& OutOwner)
{
	OutOwner.SetNumUninitialized(Count);
	const int64* PathsPtr = InPaths.GetData();
	const uint8* OpenPtr = InOpened.GetData();
	int64* OwnerPtr = OutOwner.GetData();

	constexpr int32 BatchSize = 4096;
	const int32 BatchCount = FMath::DivideAndRoundUp(Count, BatchSize);
	ParallelFor(BatchCount, [&](int32 Batch)
	{
		const int32 Start = Batch * BatchSize;
		const int32 End = FMath::Min(Start + BatchSize, Count);
		for (int32 i = Start; i < End; ++i)
		{
			const int64* Row = PathsPtr + static_cast<int64>(i) * Depth;
			int64 Selected = Row[0];
			for (int32 L = 1; L < Depth; ++L)
			{
				if (!OpenPtr[Row[L - 1]])
				{
					break;
				}
				Selected = Row[L];
			}
			OwnerPtr[i] = Selected;
		}
	}, EParallelForFlags::BackgroundPriority);
}

bool FAdaShareGSStreamDecoder::DecodeMotionPacket(
	const TArray<uint8>& Packet,
	int32 ExpectedFrame,
	int32& OutOldCount,
	int32& OutBirthCount,
	TArray<int64>& OutSurvivorRows,
	TArray<int64>& OutBirthSources,
	TArray<float>& OutBirthXYZ,
	TArray<float>& OutBirthRotation,
	FString& OutError)
{
	if (Packet.Num() < 8)
	{
		OutError = TEXT("Truncated motion packet");
		return false;
	}

	const bool bIsPlanar =
		MagicEquals(Packet.GetData(), "SVI1") ||
		MagicEquals(Packet.GetData(), "SVZ1") ||
		MagicEquals(Packet.GetData(), "SVX1");

	TArray<uint8> UnpackedBuf;
	FByteCursor PrefixCur;
	FByteCursor SparseCur;
	bool bPlanarLayout = false;

	if (bIsPlanar)
	{
		bPlanarLayout = true;
		uint32 RawLength = 0;
		if (!UnpackPlanarEnvelope(Packet.GetData(), Packet.Num(), "SVI1", "SVZ1", "SVX1", 512ll * 1024 * 1024, UnpackedBuf, RawLength, OutError))
		{
			return false;
		}
		SparseCur = FByteCursor{ UnpackedBuf.GetData(), UnpackedBuf.Num(), 0 };
		uint32 PrefixLen = 0;
		const uint8* PrefixPtr = nullptr;
		if (!SparseCur.ReadVarintU32(PrefixLen) || !SparseCur.Take(PrefixLen, PrefixPtr))
		{
			OutError = TEXT("Truncated planar motion prefix");
			return false;
		}
		PrefixCur = FByteCursor{ PrefixPtr, PrefixLen, 0 };
	}
	else
	{
		// Support raw SPG1..8 and zlib/xz wrapped SPC1..8 / SPL1..8
		const uint8* M = Packet.GetData();
		const uint8* RawPtr = M;
		int64 RawSize = Packet.Num();
		if (M[0] == 'S' && M[1] == 'P' && (M[2] == 'C' || M[2] == 'L') && M[3] >= '1' && M[3] <= '8')
		{
			FByteCursor WrapCur{ M, Packet.Num(), 4 };
			uint64 RawLen = 0;
			if (!WrapCur.ReadVarintU64(RawLen) || RawLen > 512ull * 1024 * 1024)
			{
				OutError = TEXT("Invalid compressed motion wrapper length");
				return false;
			}
			const bool bOk = (M[2] == 'C')
				? AdaShareGSCompression::DecompressZlib(WrapCur.Data + WrapCur.Pos, WrapCur.Remaining(), static_cast<int64>(RawLen), UnpackedBuf, OutError)
				: AdaShareGSCompression::DecompressXZ(WrapCur.Data + WrapCur.Pos, WrapCur.Remaining(), static_cast<int64>(RawLen), UnpackedBuf, OutError);
			if (!bOk) return false;
			RawPtr = UnpackedBuf.GetData();
			RawSize = UnpackedBuf.Num();
		}
		if (RawSize < 4 + 32 + 16)
		{
			OutError = TEXT("Motion packet too small");
			return false;
		}
		PrefixCur = FByteCursor{ RawPtr, RawSize - 16, 0 };
	}

	const uint8* Magic = nullptr;
	const uint8* PriorDigest = nullptr;
	if (!PrefixCur.Take(4, Magic) || !PrefixCur.Take(32, PriorDigest))
	{
		OutError = TEXT("Truncated motion packet header");
		return false;
	}

	if (!(Magic[0] == 'S' && Magic[1] == 'P' && Magic[2] == 'G' && Magic[3] >= '1' && Magic[3] <= '8'))
	{
		OutError = FString::Printf(TEXT("Unsupported motion stream magic '%c%c%c%c' (expected SPG1..SPG8)"),
			Magic[0], Magic[1], Magic[2], Magic[3]);
		return false;
	}
	const int32 SpgVer = Magic[3] - '0';
	const bool bRelative = (SpgVer == 2 || SpgVer == 4 || SpgVer == 6 || SpgVer == 8);
	const bool bTranslationOnly = (SpgVer == 3 || SpgVer == 4 || SpgVer == 7 || SpgVer == 8);
	const bool bOffsetPose = (SpgVer >= 5 && SpgVer <= 8);

	uint32 FrameIdx = 0, Regions = 0, Count = 0, BirthCount = 0;
	if (!PrefixCur.ReadVarintU32(FrameIdx) || !PrefixCur.ReadVarintU32(Regions) ||
		!PrefixCur.ReadVarintU32(Count) || !PrefixCur.ReadVarintU32(BirthCount))
	{
		OutError = TEXT("Corrupt motion packet dimensions");
		return false;
	}
	if (static_cast<int32>(FrameIdx) != ExpectedFrame ||
		static_cast<int32>(Regions) != State.Parents.Num() ||
		Count == 0 || static_cast<int32>(Count) > State.SplatCount)
	{
		OutError = FString::Printf(TEXT("Motion dimensions mismatch: frame=%u (expected %d), regions=%u, count=%u"),
			FrameIdx, ExpectedFrame, Regions, Count);
		return false;
	}

	double Extent = 0, StepExtent = 0, StepRotation = 0, GsStepExtent = 0, GsStepRotation = 0;
	if (!PrefixCur.ReadF64LE(Extent) || !PrefixCur.ReadF64LE(StepExtent) ||
		!PrefixCur.ReadF64LE(StepRotation) || !PrefixCur.ReadF64LE(GsStepExtent) ||
		!PrefixCur.ReadF64LE(GsStepRotation))
	{
		OutError = TEXT("Truncated motion quantization scalars");
		return false;
	}

	// Survivor mapping
	uint8 SurvivorMode = 0;
	if (!PrefixCur.ReadU8(SurvivorMode))
	{
		OutError = TEXT("Missing survivor mode");
		return false;
	}
	const bool bIdentitySurvivors = (SurvivorMode == 0);
	OutSurvivorRows.Reset();
	if (SurvivorMode == 0)
	{
		if (static_cast<int32>(Count) != State.SplatCount)
		{
			OutError = TEXT("Identity survivor count mismatch");
			return false;
		}
	}
	else if (SurvivorMode == 1)
	{
		uint32 DeletedCount = 0;
		if (!PrefixCur.ReadVarintU32(DeletedCount) || static_cast<int32>(DeletedCount) != State.SplatCount - static_cast<int32>(Count))
		{
			OutError = TEXT("Invalid deleted count");
			return false;
		}
		TArray<uint8> IsDeleted;
		IsDeleted.SetNumZeroed(State.SplatCount);
		int64 PrevDel = -1;
		for (uint32 i = 0; i < DeletedCount; ++i)
		{
			uint32 Gap = 0;
			if (!PrefixCur.ReadVarintU32(Gap))
			{
				OutError = TEXT("Truncated deletion gap");
				return false;
			}
			PrevDel += static_cast<int64>(Gap) + 1;
			if (PrevDel < 0 || PrevDel >= State.SplatCount || IsDeleted[PrevDel])
			{
				OutError = TEXT("Invalid deletion index");
				return false;
			}
			IsDeleted[PrevDel] = 1;
		}
		OutSurvivorRows.Reserve(static_cast<int32>(Count));
		for (int32 r = 0; r < State.SplatCount; ++r)
		{
			if (!IsDeleted[r]) OutSurvivorRows.Add(r);
		}
	}
	else
	{
		OutError = TEXT("Unknown survivor mapping mode");
		return false;
	}

	// Parent edits (must be 0 for spatial tree)
	uint32 ParentEdits = 0;
	if (!PrefixCur.ReadVarintU32(ParentEdits) || ParentEdits != 0)
	{
		OutError = TEXT("Spatial motion packet cannot reparent tree");
		return false;
	}

	// Opened bitset (little-endian bit order)
	const int32 BitBytes = (static_cast<int32>(Regions) + 7) / 8;
	const uint8* OpenBits = nullptr;
	if (!PrefixCur.Take(BitBytes, OpenBits))
	{
		OutError = TEXT("Truncated spatial gate bitset");
		return false;
	}
	TArray<uint8> NewOpened;
	NewOpened.SetNumUninitialized(static_cast<int32>(Regions));
	for (uint32 r = 0; r < Regions; ++r)
	{
		NewOpened[r] = (OpenBits[r >> 3] >> (r & 7u)) & 1u;
	}
	if (!NewOpened[0])
	{
		OutError = TEXT("Root spatial gate must be open");
		return false;
	}

	// Read sparse region and point motion symbols
	FByteCursor& BodyCur = bPlanarLayout ? SparseCur : PrefixCur;
	TArray<int32> RegTRows, RegRRows, GsTRows, GsRRows;
	TArray<int16> RegTVal, RegRVal, GsTVal, GsRVal;

	if (bPlanarLayout)
	{
		if (!ReadPlanarSparseMotion(BodyCur, static_cast<int32>(Regions) - 1, RegTRows, RegTVal, RegRRows, RegRVal, OutError) ||
			!ReadPlanarSparseMotion(BodyCur, static_cast<int32>(Count), GsTRows, GsTVal, GsRRows, GsRVal, OutError))
		{
			return false;
		}
	}
	else
	{
		if (!ReadRawSparseMotion(BodyCur, static_cast<int32>(Regions) - 1, true, RegTRows, RegTVal, RegRRows, RegRVal, OutError) ||
			!ReadRawSparseMotion(BodyCur, static_cast<int32>(Count), true, GsTRows, GsTVal, GsRRows, GsRVal, OutError))
		{
			return false;
		}
	}

	// Births tail
	OutBirthSources.Reset();
	OutBirthXYZ.Reset();
	OutBirthRotation.Reset();
	double BirthSteps[2] = { 0.0, 0.0 };
	TArray<int32> BirthSymbols;

	if (BirthCount > 0)
	{
		OutBirthSources.SetNumUninitialized(static_cast<int32>(BirthCount));
		for (uint32 i = 0; i < BirthCount; ++i)
		{
			uint32 Src = 0;
			if (!BodyCur.ReadVarintU32(Src) || Src >= Count)
			{
				OutError = TEXT("Invalid birth source row");
				return false;
			}
			OutBirthSources[i] = static_cast<int64>(Src);
		}

		const int32 PoseWidth = bTranslationOnly ? 3 : 7;
		if (bOffsetPose)
		{
			if (!BodyCur.ReadF64LE(BirthSteps[0]) || !BodyCur.ReadF64LE(BirthSteps[1]))
			{
				OutError = TEXT("Truncated birth pose steps");
				return false;
			}
			BirthSymbols.SetNumUninitialized(static_cast<int32>(BirthCount) * PoseWidth);
			for (int32 k = 0; k < BirthSymbols.Num(); ++k)
			{
				uint32 Sym = 0;
				if (!BodyCur.ReadVarintU32(Sym))
				{
					OutError = TEXT("Truncated birth pose symbol");
					return false;
				}
				BirthSymbols[k] = ZigZagDecodeI32(Sym);
			}
		}
		else
		{
			OutBirthXYZ.SetNumUninitialized(static_cast<int32>(BirthCount) * 3);
			if (!bTranslationOnly)
			{
				OutBirthRotation.SetNumUninitialized(static_cast<int32>(BirthCount) * 4);
			}
			for (uint32 i = 0; i < BirthCount; ++i)
			{
				for (int32 c = 0; c < 3; ++c)
				{
					if (!BodyCur.ReadF32LE(OutBirthXYZ[i * 3 + c]))
					{
						OutError = TEXT("Truncated birth xyz");
						return false;
					}
				}
				if (!bTranslationOnly)
				{
					for (int32 c = 0; c < 4; ++c)
					{
						if (!BodyCur.ReadF32LE(OutBirthRotation[i * 4 + c]))
						{
							OutError = TEXT("Truncated birth rotation");
							return false;
						}
					}
				}
			}
		}
	}
	else if (bOffsetPose)
	{
		// Even with 0 births, offset_pose stores 16 bytes of birth steps!
		if (!BodyCur.ReadF64LE(BirthSteps[0]) || !BodyCur.ReadF64LE(BirthSteps[1]))
		{
			OutError = TEXT("Truncated birth pose steps");
			return false;
		}
	}

	// Gather surviving base poses if deletions occurred
	if (!bIdentitySurvivors)
	{
		const int32 OldCount = static_cast<int32>(Count);
		auto GatherFloats = [&](TArray<float>& Arr, int32 Stride)
		{
			TArray<float> Next;
			Next.SetNumUninitialized(OldCount * Stride);
			for (int32 i = 0; i < OldCount; ++i)
			{
				FMemory::Memcpy(Next.GetData() + static_cast<int64>(i) * Stride,
					Arr.GetData() + OutSurvivorRows[i] * Stride, Stride * sizeof(float));
			}
			Arr = MoveTemp(Next);
		};
		GatherFloats(State.XYZ, 3);
		GatherFloats(State.Rotation, 4);
		GatherFloats(State.LogScale, 3);
		GatherFloats(State.Opacity, 1);
		GatherFloats(State.SHDC, 3);
		if (State.RestCoeffs > 0)
		{
			GatherFloats(State.SHRest, State.RestCoeffs * 3);
		}
		if (!bHasSpatialCenters && State.SpatialDepth > 0)
		{
			TArray<int64> NextPaths;
			NextPaths.SetNumUninitialized(OldCount * State.SpatialDepth);
			for (int32 i = 0; i < OldCount; ++i)
			{
				FMemory::Memcpy(NextPaths.GetData() + static_cast<int64>(i) * State.SpatialDepth,
					State.Paths.GetData() + OutSurvivorRows[i] * State.SpatialDepth, State.SpatialDepth * sizeof(int64));
			}
			State.Paths = MoveTemp(NextPaths);
		}
		State.SplatCount = OldCount;
	}

	// Re-route only surviving points whose XYZ moved since the last frame
	const int32 OldCount = static_cast<int32>(Count);
	const double RouteStart = FPlatformTime::Seconds();
	int32 Rerouted = 0;
	if (bHasSpatialCenters)
	{
		const uint8* DirtyMask = (bIdentitySurvivors && State.DirtyXYZ.Num() == OldCount) ? State.DirtyXYZ.GetData() : nullptr;
		if (DirtyMask)
		{
			for (int32 i = 0; i < OldCount; ++i) Rerouted += DirtyMask[i];
		}
		else
		{
			Rerouted = OldCount;
		}
		if (Rerouted > 0)
		{
			SpatialRoute(State.XYZ.GetData(), OldCount, State.SpatialDepth, State.Paths, DirtyMask);
		}
	}
	State.Opened = MoveTemp(NewOpened);
	SpatialOwner(State.Paths, OldCount, State.SpatialDepth, State.Opened, State.Owner);
	LastProfile.RouteMs = (FPlatformTime::Seconds() - RouteStart) * 1000.0;
	LastProfile.ReroutedCount = Rerouted;

	const double ApplyStart = FPlatformTime::Seconds();

	// Materialize dense regional symbols (int32 for exact relative accumulation)
	TArray<int32> RegTInt;
	TArray<int32> RegRInt;
	RegTInt.SetNumZeroed(static_cast<int32>(Regions) * 3);
	RegRInt.SetNumZeroed(static_cast<int32>(Regions) * 3);
	for (int32 i = 0; i < RegTRows.Num(); ++i)
	{
		const int32 Node = RegTRows[i] + 1;
		RegTInt[Node * 3 + 0] = RegTVal[i * 3 + 0];
		RegTInt[Node * 3 + 1] = RegTVal[i * 3 + 1];
		RegTInt[Node * 3 + 2] = RegTVal[i * 3 + 2];
	}
	for (int32 i = 0; i < RegRRows.Num(); ++i)
	{
		const int32 Node = RegRRows[i] + 1;
		RegRInt[Node * 3 + 0] = RegRVal[i * 3 + 0];
		RegRInt[Node * 3 + 1] = RegRVal[i * 3 + 1];
		RegRInt[Node * 3 + 2] = RegRVal[i * 3 + 2];
	}

	if (bRelative)
	{
		for (int32 Node = 1; Node < static_cast<int32>(Regions); ++Node)
		{
			const int32 Parent = static_cast<int32>(State.Parents[Node]);
			RegTInt[Node * 3 + 0] += RegTInt[Parent * 3 + 0];
			RegTInt[Node * 3 + 1] += RegTInt[Parent * 3 + 1];
			RegTInt[Node * 3 + 2] += RegTInt[Parent * 3 + 2];
			RegRInt[Node * 3 + 0] += RegRInt[Parent * 3 + 0];
			RegRInt[Node * 3 + 1] += RegRInt[Parent * 3 + 1];
			RegRInt[Node * 3 + 2] += RegRInt[Parent * 3 + 2];
		}
	}

	const float RegTStep = static_cast<float>(Extent * StepExtent);
	const float RegRStep = static_cast<float>(StepRotation);
	const float GsTStep = static_cast<float>(Extent * GsStepExtent);
	const float GsRStep = static_cast<float>(GsStepRotation);

	TArray<float> RegTF;
	TArray<float> RegRF;
	RegTF.SetNumUninitialized(static_cast<int32>(Regions) * 3);
	RegRF.SetNumUninitialized(static_cast<int32>(Regions) * 3);
	for (int32 k = 0; k < static_cast<int32>(Regions) * 3; ++k)
	{
		RegTF[k] = static_cast<float>(RegTInt[k]) * RegTStep;
		RegRF[k] = static_cast<float>(RegRInt[k]) * RegRStep;
	}

	// Apply regional + per-GS translation and rotation in parallel
	const bool bHasGsR = (!bTranslationOnly && GsRRows.Num() > 0);
	const bool bHasAnyRegR = (!bTranslationOnly && RegRRows.Num() > 0);

	// Scatter sparse per-GS residuals into flat lookup arrays only when needed
	// For rotation: build a dense lookup ONLY if per-GS rotations exist (saves memset when 0)
	TArray<float> DenseGsR;
	if (bHasGsR)
	{
		DenseGsR.SetNumZeroed(OldCount * 3);
		for (int32 i = 0; i < GsRRows.Num(); ++i)
		{
			const int32 Row = GsRRows[i];
			DenseGsR[Row * 3 + 0] = static_cast<float>(GsRVal[i * 3 + 0]) * GsRStep;
			DenseGsR[Row * 3 + 1] = static_cast<float>(GsRVal[i * 3 + 1]) * GsRStep;
			DenseGsR[Row * 3 + 2] = static_cast<float>(GsRVal[i * 3 + 2]) * GsRStep;
		}
	}

	State.DirtyXYZ.SetNumZeroed(OldCount);
	uint8* DirtyPtr = State.DirtyXYZ.GetData();

	float* XyzPtr = State.XYZ.GetData();
	float* RotPtr = State.Rotation.GetData();
	const int64* OwnerPtr = State.Owner.GetData();
	const float* RegTFPtr = RegTF.GetData();
	const float* RegRFPtr = RegRF.GetData();
	const float* DenseGsRPtr = bHasGsR ? DenseGsR.GetData() : nullptr;

	constexpr int32 BatchSize = 4096;
	const int32 BatchCount = FMath::DivideAndRoundUp(OldCount, BatchSize);
	ParallelFor(BatchCount, [&](int32 Batch)
	{
		const int32 Start = Batch * BatchSize;
		const int32 End = FMath::Min(Start + BatchSize, OldCount);
		for (int32 i = Start; i < End; ++i)
		{
			const int64 O = OwnerPtr[i];
			const float* RT = RegTFPtr + O * 3;
			if (RT[0] != 0.0f || RT[1] != 0.0f || RT[2] != 0.0f)
			{
				XyzPtr[i * 3 + 0] += RT[0];
				XyzPtr[i * 3 + 1] += RT[1];
				XyzPtr[i * 3 + 2] += RT[2];
				DirtyPtr[i] = 1;
			}

			if (bHasAnyRegR || bHasGsR)
			{
				float Rv[3] = {
					RegRFPtr[O * 3 + 0] + (DenseGsRPtr ? DenseGsRPtr[i * 3 + 0] : 0.0f),
					RegRFPtr[O * 3 + 1] + (DenseGsRPtr ? DenseGsRPtr[i * 3 + 1] : 0.0f),
					RegRFPtr[O * 3 + 2] + (DenseGsRPtr ? DenseGsRPtr[i * 3 + 2] : 0.0f)
				};
				if (Rv[0] != 0.0f || Rv[1] != 0.0f || Rv[2] != 0.0f)
				{
					float OutQ[4];
					ApplyRotVecToQuat(Rv, RotPtr + i * 4, OutQ);
					RotPtr[i * 4 + 0] = OutQ[0];
					RotPtr[i * 4 + 1] = OutQ[1];
					RotPtr[i * 4 + 2] = OutQ[2];
					RotPtr[i * 4 + 3] = OutQ[3];
				}
			}
		}
	}, EParallelForFlags::BackgroundPriority);

	// Apply sparse per-GS translation residuals directly (no dense zero array needed!)
	for (int32 i = 0; i < GsTRows.Num(); ++i)
	{
		const int32 Row = GsTRows[i];
		XyzPtr[Row * 3 + 0] += static_cast<float>(GsTVal[i * 3 + 0]) * GsTStep;
		XyzPtr[Row * 3 + 1] += static_cast<float>(GsTVal[i * 3 + 1]) * GsTStep;
		XyzPtr[Row * 3 + 2] += static_cast<float>(GsTVal[i * 3 + 2]) * GsTStep;
		DirtyPtr[Row] = 1;
	}
	LastProfile.MotionApplyMs = (FPlatformTime::Seconds() - ApplyStart) * 1000.0;

	// Materialize birth poses if any
	if (BirthCount > 0)
	{
		if (bOffsetPose)
		{
			const int32 PoseWidth = bTranslationOnly ? 3 : 7;
			const float PosStep = static_cast<float>(BirthSteps[0]);
			const float RotStep = static_cast<float>(BirthSteps[1]);
			OutBirthXYZ.SetNumUninitialized(static_cast<int32>(BirthCount) * 3);
			OutBirthRotation.SetNumUninitialized(static_cast<int32>(BirthCount) * 4);
			for (uint32 i = 0; i < BirthCount; ++i)
			{
				const int64 Src = OutBirthSources[i];
				const int32* Sym = BirthSymbols.GetData() + static_cast<int64>(i) * PoseWidth;
				OutBirthXYZ[i * 3 + 0] = XyzPtr[Src * 3 + 0] + static_cast<float>(Sym[0]) * PosStep;
				OutBirthXYZ[i * 3 + 1] = XyzPtr[Src * 3 + 1] + static_cast<float>(Sym[1]) * PosStep;
				OutBirthXYZ[i * 3 + 2] = XyzPtr[Src * 3 + 2] + static_cast<float>(Sym[2]) * PosStep;
				if (bTranslationOnly)
				{
					FMemory::Memcpy(OutBirthRotation.GetData() + i * 4, RotPtr + Src * 4, 4 * sizeof(float));
				}
				else
				{
					const float* Q = RotPtr + Src * 4;
					const float Norm = FMath::Max(std::sqrt(Q[0] * Q[0] + Q[1] * Q[1] + Q[2] * Q[2] + Q[3] * Q[3]), 1e-12f);
					OutBirthRotation[i * 4 + 0] = Q[0] / Norm + static_cast<float>(Sym[3]) * RotStep;
					OutBirthRotation[i * 4 + 1] = Q[1] / Norm + static_cast<float>(Sym[4]) * RotStep;
					OutBirthRotation[i * 4 + 2] = Q[2] / Norm + static_cast<float>(Sym[5]) * RotStep;
					OutBirthRotation[i * 4 + 3] = Q[3] / Norm + static_cast<float>(Sym[6]) * RotStep;
				}
			}
		}
		else if (bTranslationOnly)
		{
			OutBirthRotation.SetNumUninitialized(static_cast<int32>(BirthCount) * 4);
			for (uint32 i = 0; i < BirthCount; ++i)
			{
				const int64 Src = OutBirthSources[i];
				FMemory::Memcpy(OutBirthRotation.GetData() + i * 4, RotPtr + Src * 4, 4 * sizeof(float));
			}
		}
	}

	State.FrameIndex = ExpectedFrame;
	OutOldCount = OldCount;
	OutBirthCount = static_cast<int32>(BirthCount);
	return true;
}

bool FAdaShareGSStreamDecoder::DecodeOpacityPacket(
	const uint8* Data,
	int64 Size,
	int32 ExpectedFrame,
	int32 ExpectedCount,
	float* InOutLogits,
	FString& OutError) const
{
	if (Size < 8)
	{
		OutError = TEXT("Truncated opacity packet");
		return false;
	}

	const bool bIsPlanar =
		MagicEquals(Data, "OVI1") ||
		MagicEquals(Data, "OVZ1") ||
		MagicEquals(Data, "OVX1");

	TArray<uint8> LayoutBuf;
	const uint8* HeaderPtr = Data;
	FByteCursor Cur;

	if (bIsPlanar)
	{
		uint32 RawLength = 0;
		if (!UnpackPlanarEnvelope(Data, Size, "OVI1", "OVZ1", "OVX1", 60 + 64ll * 1024 * 1024, LayoutBuf, RawLength, OutError))
		{
			return false;
		}
		if (LayoutBuf.Num() < 60)
		{
			OutError = TEXT("Truncated planar opacity header");
			return false;
		}
		HeaderPtr = LayoutBuf.GetData();
		Cur = FByteCursor{ LayoutBuf.GetData(), LayoutBuf.Num(), 60 };
	}
	else if (Size < 60)
	{
		OutError = TEXT("Truncated opacity header");
		return false;
	}

	// OPACITY_HEADER: <4sIIIfII32s (60 bytes)
	int32 Mode = -1;
	if (MagicEquals(HeaderPtr, "OPD1")) Mode = 1;       // logit
	else if (MagicEquals(HeaderPtr, "OPD2")) Mode = 2;  // alpha
	else if (MagicEquals(HeaderPtr, "OPD3")) Mode = 3;  // saturated_alpha
	else if (MagicEquals(HeaderPtr, "OPD4")) Mode = 4;  // alpha_canonical
	else
	{
		OutError = TEXT("Unsupported opacity packet magic");
		return false;
	}

	uint32 Frame = 0, Count = 0, NonZero = 0, BodyLen = 0, Checksum = 0;
	float Step = 0.0f;
	FMemory::Memcpy(&Frame, HeaderPtr + 4, 4);
	FMemory::Memcpy(&Count, HeaderPtr + 8, 4);
	FMemory::Memcpy(&NonZero, HeaderPtr + 12, 4);
	FMemory::Memcpy(&Step, HeaderPtr + 16, 4);
	FMemory::Memcpy(&BodyLen, HeaderPtr + 20, 4);
	FMemory::Memcpy(&Checksum, HeaderPtr + 24, 4);

	if (static_cast<int32>(Frame) != ExpectedFrame || static_cast<int32>(Count) != ExpectedCount ||
		NonZero == 0 || NonZero > Count || !FMath::IsFinite(Step) || Step <= 0.0f)
	{
		OutError = TEXT("Opacity packet header mismatch");
		return false;
	}

	TArray<int32> Rows;
	TArray<int16> Values;
	Rows.SetNumUninitialized(static_cast<int32>(NonZero));
	Values.SetNumUninitialized(static_cast<int32>(NonZero));

	if (bIsPlanar)
	{
		int64 Prev = -1;
		for (uint32 i = 0; i < NonZero; ++i)
		{
			uint32 Gap = 0;
			if (!Cur.ReadVarintU32(Gap) || Gap == 0)
			{
				OutError = TEXT("Invalid planar opacity row gap");
				return false;
			}
			Prev += static_cast<int64>(Gap);
			if (Prev >= ExpectedCount)
			{
				OutError = TEXT("Planar opacity row out of bounds");
				return false;
			}
			Rows[i] = static_cast<int32>(Prev);
		}
		for (uint32 i = 0; i < NonZero; ++i)
		{
			uint32 Sym = 0;
			if (!Cur.ReadVarintU32(Sym) || Sym > 65535u)
			{
				OutError = TEXT("Invalid planar opacity symbol");
				return false;
			}
			Values[i] = ZigZagDecodeI16(Sym);
		}
	}
	else
	{
		TArray<uint8> Body;
		if (!AdaShareGSCompression::DecompressZlib(Data + 60, Size - 60, BodyLen, Body, OutError))
		{
			return false;
		}
		FByteCursor BodyCur{ Body.GetData(), Body.Num(), 0 };
		int64 Prev = -1;
		for (uint32 i = 0; i < NonZero; ++i)
		{
			uint32 Gap = 0;
			int16 Val = 0;
			if (!BodyCur.ReadVarintU32(Gap) || Gap == 0 || !BodyCur.ReadI16LE(Val))
			{
				OutError = TEXT("Corrupt opacity body entry");
				return false;
			}
			Prev += static_cast<int64>(Gap);
			if (Prev >= ExpectedCount)
			{
				OutError = TEXT("Opacity row out of bounds");
				return false;
			}
			Rows[i] = static_cast<int32>(Prev);
			Values[i] = Val;
		}
	}

	static const float SatThreshold = static_cast<float>(std::log(0.99 / 0.01));
	const float SatStep = static_cast<float>(static_cast<double>(Step) * 0.25);

	for (uint32 i = 0; i < NonZero; ++i)
	{
		const int32 Row = Rows[i];
		const int16 Val = Values[i];
		if (Val == 0) continue;

		if (Mode == 1)
		{
			InOutLogits[Row] += static_cast<float>(Val) * Step;
		}
		else if (Mode == 2 || Mode == 4)
		{
			InOutLogits[Row] = ApplyAlphaOpacityStep(InOutLogits[Row], Val, Step);
		}
		else // Mode == 3 (saturated_alpha)
		{
			if (InOutLogits[Row] >= SatThreshold)
			{
				InOutLogits[Row] = ApplyAlphaOpacityStep(InOutLogits[Row], Val, SatStep);
			}
			else
			{
				InOutLogits[Row] += static_cast<float>(Val) * Step;
			}
		}
	}
	return true;
}

bool FAdaShareGSStreamDecoder::DecodeFullAttrPacket(
	const uint8* Data,
	int64 Size,
	int32 ExpectedFrame,
	int32 ExpectedCount,
	int32 ExpectedRest,
	float* InOutLogScale,
	float* InOutSHDC,
	float* InOutSHRest,
	FString& OutError) const
{
	// HEADER: <4sIII3dI32sI = 80 bytes
	if (Size < 80 || !MagicEquals(Data, "FUA3"))
	{
		OutError = TEXT("Invalid or truncated FUA3 header");
		return false;
	}

	uint32 Frame = 0, Rows = 0, Coeff = 0, BodyLen = 0;
	double Steps[3] = { 0.0, 0.0, 0.0 };
	FMemory::Memcpy(&Frame, Data + 4, 4);
	FMemory::Memcpy(&Rows, Data + 8, 4);
	FMemory::Memcpy(&Coeff, Data + 12, 4);
	FMemory::Memcpy(Steps, Data + 16, 24);
	FMemory::Memcpy(&BodyLen, Data + 40, 4);

	if (static_cast<int32>(Frame) != ExpectedFrame ||
		static_cast<int32>(Rows) != ExpectedCount ||
		static_cast<int32>(Coeff) != ExpectedRest)
	{
		OutError = TEXT("FUA3 packet metadata mismatch");
		return false;
	}

	TArray<uint8> Body;
	if (!AdaShareGSCompression::DecompressZlib(Data + 80, Size - 80, BodyLen, Body, OutError))
	{
		return false;
	}

	FByteCursor Cur{ Body.GetData(), Body.Num(), 0 };
	const int32 Widths[3] = { 3, 3, ExpectedRest * 3 };
	float* Targets[3] = { InOutLogScale, InOutSHDC, InOutSHRest };

	for (int32 Field = 0; Field < 3; ++Field)
	{
		uint32 Active = 0;
		if (!Cur.ReadU32LE(Active) || static_cast<int32>(Active) > ExpectedCount)
		{
			OutError = TEXT("Invalid FUA3 active row count");
			return false;
		}
		const int32 Width = Widths[Field];
		if (Width == 0 && Active > 0)
		{
			OutError = TEXT("Non-empty FUA3 section for zero-width field");
			return false;
		}
		if (Active == 0) continue;

		TArray<int32> Indices;
		Indices.SetNumUninitialized(static_cast<int32>(Active));
		int64 Prev = -1;
		for (uint32 i = 0; i < Active; ++i)
		{
			uint32 Gap = 0;
			if (!Cur.ReadVarintU32(Gap) || Gap == 0)
			{
				OutError = TEXT("Invalid FUA3 row gap");
				return false;
			}
			Prev += static_cast<int64>(Gap);
			if (Prev >= ExpectedCount)
			{
				OutError = TEXT("FUA3 row index out of bounds");
				return false;
			}
			Indices[i] = static_cast<int32>(Prev);
		}

		const int64 Components = static_cast<int64>(Active) * Width;
		const uint8* Plane = nullptr;
		if (!Cur.Take(Components * 2, Plane))
		{
			OutError = TEXT("Truncated FUA3 zigzag byteplane");
			return false;
		}

		const uint8* LowBytes = Plane;
		const uint8* HighBytes = Plane + Components;
		const float StepF = static_cast<float>(Steps[Field]);
		float* DstBase = Targets[Field];

		for (uint32 i = 0; i < Active; ++i)
		{
			float* DstRow = DstBase + static_cast<int64>(Indices[i]) * Width;
			const int64 CompBase = static_cast<int64>(i) * Width;
			for (int32 c = 0; c < Width; ++c)
			{
				const uint16 Word = static_cast<uint16>(LowBytes[CompBase + c]) |
				                    (static_cast<uint16>(HighBytes[CompBase + c]) << 8);
				const int16 Val = ZigZagDecodeI16(Word);
				if (Val != 0)
				{
					DstRow[c] += static_cast<float>(Val) * StepF;
				}
			}
		}
	}

	if (Cur.Remaining() != 0)
	{
		OutError = TEXT("Unexpected trailing bytes in FUA3 body");
		return false;
	}
	return true;
}

bool FAdaShareGSStreamDecoder::DecodeRegionalFullPacket(
	const TArray<uint8>& Packet,
	int32 ExpectedFrame,
	int32 OldCount,
	FString& OutError)
{
	// REGIONAL_ATTRIBUTE_HEADER: <4sIII (16 bytes)
	if (Packet.Num() < 16 || !MagicEquals(Packet.GetData(), "RFA1"))
	{
		OutError = TEXT("Invalid or truncated RFA1 header");
		return false;
	}
	uint32 Frame = 0, NAttr = 0, NAlpha = 0;
	FMemory::Memcpy(&Frame, Packet.GetData() + 4, 4);
	FMemory::Memcpy(&NAttr, Packet.GetData() + 8, 4);
	FMemory::Memcpy(&NAlpha, Packet.GetData() + 12, 4);
	if (static_cast<int32>(Frame) != ExpectedFrame ||
		16ll + static_cast<int64>(NAttr) + static_cast<int64>(NAlpha) != Packet.Num())
	{
		OutError = TEXT("RFA1 packet size or frame mismatch");
		return false;
	}

	const int32 NumNodes = State.Parents.Num();
	const int32 Rest = State.RestCoeffs;
	const int32 RestWidth = Rest * 3;
	const int64* OwnerPtr = State.Owner.GetData();

	if (NAttr > 0)
	{
		TArray<float> NodeLogScale;
		TArray<float> NodeSHDC;
		TArray<float> NodeSHRest;
		NodeLogScale.SetNumZeroed(NumNodes * 3);
		NodeSHDC.SetNumZeroed(NumNodes * 3);
		NodeSHRest.SetNumZeroed(NumNodes * RestWidth);

		if (!DecodeFullAttrPacket(
			Packet.GetData() + 16, NAttr, ExpectedFrame, NumNodes, Rest,
			NodeLogScale.GetData(), NodeSHDC.GetData(), NodeSHRest.GetData(), OutError))
		{
			return false;
		}

		// Track which nodes actually have non-zero updates so we skip untouched splats
		TArray<uint8> NodeMask;
		NodeMask.SetNumZeroed(NumNodes);
		for (int32 n = 0; n < NumNodes; ++n)
		{
			uint8 Mask = 0;
			if (NodeLogScale[n * 3 + 0] != 0.0f || NodeLogScale[n * 3 + 1] != 0.0f || NodeLogScale[n * 3 + 2] != 0.0f) Mask |= 1;
			if (NodeSHDC[n * 3 + 0] != 0.0f || NodeSHDC[n * 3 + 1] != 0.0f || NodeSHDC[n * 3 + 2] != 0.0f) Mask |= 2;
			for (int32 c = 0; c < RestWidth; ++c)
			{
				if (NodeSHRest[static_cast<int64>(n) * RestWidth + c] != 0.0f)
				{
					Mask |= 4;
					break;
				}
			}
			NodeMask[n] = Mask;
		}

		float* LogScalePtr = State.LogScale.GetData();
		float* SHDCPtr = State.SHDC.GetData();
		float* SHRestPtr = State.SHRest.GetData();
		const float* NLS = NodeLogScale.GetData();
		const float* NDC = NodeSHDC.GetData();
		const float* NRest = NodeSHRest.GetData();
		const uint8* MaskPtr = NodeMask.GetData();

		constexpr int32 BatchSize = 4096;
		const int32 BatchCount = FMath::DivideAndRoundUp(OldCount, BatchSize);
		ParallelFor(BatchCount, [&](int32 Batch)
		{
			const int32 Start = Batch * BatchSize;
			const int32 End = FMath::Min(Start + BatchSize, OldCount);
			for (int32 i = Start; i < End; ++i)
			{
				const int64 O = OwnerPtr[i];
				const uint8 M = MaskPtr[O];
				if (M == 0) continue;

				if (M & 1)
				{
					const float* Src = NLS + O * 3;
					float* Dst = LogScalePtr + i * 3;
					if (Src[0] != 0.0f) Dst[0] += Src[0];
					if (Src[1] != 0.0f) Dst[1] += Src[1];
					if (Src[2] != 0.0f) Dst[2] += Src[2];
				}
				if (M & 2)
				{
					const float* Src = NDC + O * 3;
					float* Dst = SHDCPtr + i * 3;
					if (Src[0] != 0.0f) Dst[0] += Src[0];
					if (Src[1] != 0.0f) Dst[1] += Src[1];
					if (Src[2] != 0.0f) Dst[2] += Src[2];
				}
				if (M & 4)
				{
					const float* Src = NRest + O * RestWidth;
					float* Dst = SHRestPtr + static_cast<int64>(i) * RestWidth;
					for (int32 c = 0; c < RestWidth; ++c)
					{
						if (Src[c] != 0.0f) Dst[c] += Src[c];
					}
				}
			}
		}, EParallelForFlags::BackgroundPriority);
	}

	if (NAlpha > 0)
	{
		TArray<float> NodeAlpha;
		NodeAlpha.SetNumZeroed(NumNodes);
		if (!DecodeOpacityPacket(Packet.GetData() + 16 + NAttr, NAlpha, ExpectedFrame, NumNodes, NodeAlpha.GetData(), OutError))
		{
			return false;
		}
		float* OpacityPtr = State.Opacity.GetData();
		const float* NAPtr = NodeAlpha.GetData();
		for (int32 i = 0; i < OldCount; ++i)
		{
			const float Delta = NAPtr[OwnerPtr[i]];
			if (Delta != 0.0f)
			{
				OpacityPtr[i] += Delta;
			}
		}
	}

	return true;
}

bool FAdaShareGSStreamDecoder::DecodeBirthPacket(
	const TArray<uint8>& Packet,
	int32 OldCount,
	int32 BirthCount,
	const TArray<int64>& BirthSources,
	const TArray<float>& BirthXYZ,
	const TArray<float>& BirthRotation,
	FString& OutError)
{
	if (Packet.Num() < 24)
	{
		OutError = TEXT("Truncated birth packet");
		return false;
	}
	const bool bIsRTB1 = MagicEquals(Packet.GetData(), "RTB1");
	const bool bIsRTB2 = MagicEquals(Packet.GetData(), "RTB2");
	if (!bIsRTB1 && !bIsRTB2)
	{
		OutError = TEXT("Unsupported birth packet magic");
		return false;
	}

	uint32 BaseCount = 0, Count = 0, Rest = 0, BodyLen = 0;
	uint8 Widths[4] = { 4, 4, 4, 4 };
	float Steps[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	int32 HeaderSize = 0;

	if (bIsRTB1)
	{
		// <4sIIIII = 24 bytes
		HeaderSize = 24;
		FMemory::Memcpy(&BaseCount, Packet.GetData() + 4, 4);
		FMemory::Memcpy(&Count, Packet.GetData() + 8, 4);
		FMemory::Memcpy(&Rest, Packet.GetData() + 12, 4);
		FMemory::Memcpy(&BodyLen, Packet.GetData() + 16, 4);
	}
	else
	{
		// <4sIIH4B4fII = 42 bytes
		HeaderSize = 42;
		if (Packet.Num() < HeaderSize)
		{
			OutError = TEXT("Truncated RTB2 header");
			return false;
		}
		uint16 Rest16 = 0;
		FMemory::Memcpy(&BaseCount, Packet.GetData() + 4, 4);
		FMemory::Memcpy(&Count, Packet.GetData() + 8, 4);
		FMemory::Memcpy(&Rest16, Packet.GetData() + 12, 2);
		Rest = Rest16;
		FMemory::Memcpy(Widths, Packet.GetData() + 14, 4);
		FMemory::Memcpy(Steps, Packet.GetData() + 18, 16);
		FMemory::Memcpy(&BodyLen, Packet.GetData() + 34, 4);
	}

	if (static_cast<int32>(BaseCount) != OldCount || static_cast<int32>(Count) != BirthCount ||
		static_cast<int32>(Rest) != State.RestCoeffs)
	{
		OutError = TEXT("Birth packet dimensions mismatch");
		return false;
	}

	TArray<uint8> Body;
	if (!AdaShareGSCompression::DecompressZlib(Packet.GetData() + HeaderSize, Packet.Num() - HeaderSize, BodyLen, Body, OutError))
	{
		return false;
	}

	const int32 NewTotal = OldCount + BirthCount;
	State.XYZ.Append(BirthXYZ);
	State.Rotation.Append(BirthRotation);

	int64 Cursor = 0;
	auto AppendAttr = [&](TArray<float>& Arr, int32 Stride, int32 AttrIdx)
	{
		Arr.SetNumUninitialized(NewTotal * Stride);
		const uint8 W = Widths[AttrIdx];
		const float Step = Steps[AttrIdx];
		const uint8* SrcBytes = Body.GetData() + Cursor;
		for (int32 i = 0; i < BirthCount; ++i)
		{
			float* Dst = Arr.GetData() + static_cast<int64>(OldCount + i) * Stride;
			const float* Base = Arr.GetData() + BirthSources[i] * Stride;
			for (int32 c = 0; c < Stride; ++c)
			{
				const int64 Elem = static_cast<int64>(i) * Stride + c;
				if (bIsRTB1)
				{
					FMemory::Memcpy(&Dst[c], SrcBytes + Elem * 4, 4);
				}
				else if (W == 2)
				{
					int16 V = 0;
					FMemory::Memcpy(&V, SrcBytes + Elem * 2, 2);
					Dst[c] = Base[c] + static_cast<float>(V) * Step;
				}
				else
				{
					int32 V = 0;
					FMemory::Memcpy(&V, SrcBytes + Elem * 4, 4);
					Dst[c] = Base[c] + static_cast<float>(V) * Step;
				}
			}
		}
		Cursor += static_cast<int64>(BirthCount) * Stride * W;
	};

	AppendAttr(State.LogScale, 3, 0);
	AppendAttr(State.Opacity, 1, 1);
	AppendAttr(State.SHDC, 3, 2);
	if (State.RestCoeffs > 0)
	{
		AppendAttr(State.SHRest, State.RestCoeffs * 3, 3);
	}

	// Append birth paths & owners
	if (bHasSpatialCenters)
	{
		TArray<int64> BirthPaths;
		TArray<int64> BirthOwners;
		SpatialRoute(BirthXYZ.GetData(), BirthCount, State.SpatialDepth, BirthPaths);
		SpatialOwner(BirthPaths, BirthCount, State.SpatialDepth, State.Opened, BirthOwners);
		State.Paths.Append(BirthPaths);
		State.Owner.Append(BirthOwners);
	}
	else
	{
		State.Owner.Reserve(NewTotal);
		for (int32 i = 0; i < BirthCount; ++i)
		{
			State.Owner.Add(State.Owner[BirthSources[i]]);
		}
	}

	State.DirtyXYZ.AddZeroed(BirthCount);
	State.SplatCount = NewTotal;
	return true;
}

bool FAdaShareGSStreamDecoder::StepNextFrame(FString& OutError)
{
	if (!bIsOpen)
	{
		OutError = TEXT("Stream decoder is not open");
		return false;
	}
	const int32 NextFrame = State.FrameIndex + 1;
	if (NextFrame > LastFrame)
	{
		OutError = FString::Printf(TEXT("Frame %d exceeds last available frame %d"), NextFrame, LastFrame);
		return false;
	}

	LastProfile = FStepProfile();
	const double ReadStart = FPlatformTime::Seconds();

	// Read manifest & binary packets from in-memory cache when available (zero disk I/O on loop/seek)
	bool bOpacityBeforeBirths = true;
	bool bHasOpacity = false;
	bool bHasFullAttr = false;
	bool bHasRegFull = false;

	TArray<uint8> TempMotionBytes, TempOpBytes, TempFullBytes, TempRegBytes;
	const TArray<uint8>* MotionBytesPtr = &TempMotionBytes;
	const TArray<uint8>* OpBytesPtr = &TempOpBytes;
	const TArray<uint8>* FullBytesPtr = &TempFullBytes;
	const TArray<uint8>* RegBytesPtr = &TempRegBytes;
	FCachedFramePackets* CachedFrame = FramePacketCache.Find(NextFrame);

	if (CachedFrame)
	{
		bOpacityBeforeBirths = CachedFrame->bOpacityBeforeBirths;
		bHasOpacity = CachedFrame->bHasOpacity;
		bHasFullAttr = CachedFrame->bHasFullAttr;
		bHasRegFull = CachedFrame->bHasRegFull;
		MotionBytesPtr = &CachedFrame->Motion;
		OpBytesPtr = &CachedFrame->Opacity;
		FullBytesPtr = &CachedFrame->FullAttr;
		RegBytesPtr = &CachedFrame->RegFull;
		LastProfile.ReadMs = (FPlatformTime::Seconds() - ReadStart) * 1000.0;
	}
	else
	{
		const FString ManifestPath = FPaths::Combine(Directory, FString::Printf(TEXT("frame_%03d.json"), NextFrame));
		if (FPaths::FileExists(ManifestPath))
		{
			FString Text;
			TSharedPtr<FJsonObject> Json;
			if (!FFileHelper::LoadFileToString(Text, *ManifestPath) ||
				!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Json) || !Json.IsValid())
			{
				OutError = FString::Printf(TEXT("Failed to parse manifest %s"), *ManifestPath);
				return false;
			}
			FString Timing;
			if (Json->TryGetStringField(TEXT("opacity_update_timing"), Timing))
			{
				bOpacityBeforeBirths = (Timing == TEXT("before_births"));
			}
			else
			{
				bOpacityBeforeBirths = false;
			}
			FString Tmp;
			bHasOpacity = Json->TryGetStringField(TEXT("opacity_update"), Tmp) && !Tmp.IsEmpty();
			bHasFullAttr = Json->TryGetStringField(TEXT("full_attribute_update"), Tmp) && !Tmp.IsEmpty();
			bHasRegFull = Json->TryGetStringField(TEXT("regional_full_attributes"), Tmp) && !Tmp.IsEmpty();
			if ((Json->TryGetStringField(TEXT("feature_dc_update"), Tmp) && !Tmp.IsEmpty()) ||
				(Json->TryGetStringField(TEXT("logscale_update"), Tmp) && !Tmp.IsEmpty()))
			{
				OutError = FString::Printf(TEXT("Frame %d uses legacy shdc/logscale side packets not yet enabled in native player"), NextFrame);
				return false;
			}
		}
		else
		{
			bHasOpacity = FPaths::FileExists(FPaths::Combine(Directory, FString::Printf(TEXT("opacity_%03d.bin"), NextFrame)));
			bHasFullAttr = FPaths::FileExists(FPaths::Combine(Directory, FString::Printf(TEXT("fullattr_%03d.bin"), NextFrame)));
			bHasRegFull = FPaths::FileExists(FPaths::Combine(Directory, FString::Printf(TEXT("regfull_%03d.bin"), NextFrame)));
		}

		// Read all frame binary packets concurrently on background workers
		bool bReadOk[4] = { true, true, true, true };
		const FString MotionPath = FPaths::Combine(Directory, FString::Printf(TEXT("motion_%03d.bin"), NextFrame));
		const FString OpPath = FPaths::Combine(Directory, FString::Printf(TEXT("opacity_%03d.bin"), NextFrame));
		const FString FullPath = FPaths::Combine(Directory, FString::Printf(TEXT("fullattr_%03d.bin"), NextFrame));
		const FString RegPath = FPaths::Combine(Directory, FString::Printf(TEXT("regfull_%03d.bin"), NextFrame));

		ParallelFor(4, [&](int32 Slot)
		{
			if (Slot == 0) bReadOk[0] = FFileHelper::LoadFileToArray(TempMotionBytes, *MotionPath);
			else if (Slot == 1 && bHasOpacity) bReadOk[1] = FFileHelper::LoadFileToArray(TempOpBytes, *OpPath);
			else if (Slot == 2 && bHasFullAttr) bReadOk[2] = FFileHelper::LoadFileToArray(TempFullBytes, *FullPath);
			else if (Slot == 3 && bHasRegFull) bReadOk[3] = FFileHelper::LoadFileToArray(TempRegBytes, *RegPath);
		}, EParallelForFlags::BackgroundPriority);
		LastProfile.ReadMs = (FPlatformTime::Seconds() - ReadStart) * 1000.0;

		if (!bReadOk[0]) { OutError = FString::Printf(TEXT("Failed to read %s"), *MotionPath); return false; }
		if (bHasOpacity && !bReadOk[1]) { OutError = FString::Printf(TEXT("Failed to read %s"), *OpPath); return false; }
		if (bHasFullAttr && !bReadOk[2]) { OutError = FString::Printf(TEXT("Failed to read %s"), *FullPath); return false; }
		if (bHasRegFull && !bReadOk[3]) { OutError = FString::Printf(TEXT("Failed to read %s"), *RegPath); return false; }

		const int64 FrameBytes = static_cast<int64>(TempMotionBytes.Num()) + TempOpBytes.Num() + TempFullBytes.Num() + TempRegBytes.Num();
		if (CachedPacketBytesTotal + FrameBytes <= MaxPacketCacheBytes)
		{
			FCachedFramePackets& Entry = FramePacketCache.Add(NextFrame);
			Entry.bOpacityBeforeBirths = bOpacityBeforeBirths;
			Entry.bHasOpacity = bHasOpacity;
			Entry.bHasFullAttr = bHasFullAttr;
			Entry.bHasRegFull = bHasRegFull;
			Entry.Motion = MoveTemp(TempMotionBytes);
			Entry.Opacity = MoveTemp(TempOpBytes);
			Entry.FullAttr = MoveTemp(TempFullBytes);
			Entry.RegFull = MoveTemp(TempRegBytes);
			CachedPacketBytesTotal += FrameBytes;
			CachedFrame = &Entry;
			MotionBytesPtr = &Entry.Motion;
			OpBytesPtr = &Entry.Opacity;
			FullBytesPtr = &Entry.FullAttr;
			RegBytesPtr = &Entry.RegFull;
		}
	}

	const TArray<uint8>& MotionBytes = *MotionBytesPtr;
	const TArray<uint8>& OpBytes = *OpBytesPtr;
	const TArray<uint8>& FullBytes = *FullBytesPtr;
	const TArray<uint8>& RegBytes = *RegBytesPtr;

	// 1. Decode motion packet
	int32 OldCount = 0;
	int32 BirthCount = 0;
	TArray<int64> SurvivorRows;
	TArray<int64> BirthSources;
	TArray<float> BirthXYZ;
	TArray<float> BirthRotation;

	const double MotionStart = FPlatformTime::Seconds();
	if (!DecodeMotionPacket(MotionBytes, NextFrame, OldCount, BirthCount, SurvivorRows, BirthSources, BirthXYZ, BirthRotation, OutError))
	{
		return false;
	}
	LastProfile.MotionDecompMs = FMath::Max(0.0, (FPlatformTime::Seconds() - MotionStart) * 1000.0 - LastProfile.RouteMs - LastProfile.MotionApplyMs);

	// 2 & 3. Opacity (if before_births) and FullAttr (FUA3) operate on disjoint arrays -> decode in parallel!
	if (bHasOpacity && bOpacityBeforeBirths && bHasFullAttr)
	{
		FString OpErr, FullErr;
		bool bOpOk = true, bFullOk = true;
		double OpMs = 0.0, FullMs = 0.0;
		ParallelFor(2, [&](int32 Slot)
		{
			if (Slot == 0)
			{
				const double T0 = FPlatformTime::Seconds();
				bOpOk = DecodeOpacityPacket(OpBytes.GetData(), OpBytes.Num(), NextFrame, OldCount, State.Opacity.GetData(), OpErr);
				OpMs = (FPlatformTime::Seconds() - T0) * 1000.0;
			}
			else
			{
				const double T0 = FPlatformTime::Seconds();
				bFullOk = DecodeFullAttrPacket(
					FullBytes.GetData(), FullBytes.Num(), NextFrame, OldCount, State.RestCoeffs,
					State.LogScale.GetData(), State.SHDC.GetData(), State.SHRest.GetData(), FullErr);
				FullMs = (FPlatformTime::Seconds() - T0) * 1000.0;
			}
		}, EParallelForFlags::BackgroundPriority);
		LastProfile.OpacityMs = OpMs;
		LastProfile.FullAttrMs = FullMs;
		if (!bOpOk) { OutError = OpErr; return false; }
		if (!bFullOk) { OutError = FullErr; return false; }
	}
	else
	{
		if (bHasOpacity && bOpacityBeforeBirths)
		{
			const double T0 = FPlatformTime::Seconds();
			if (!DecodeOpacityPacket(OpBytes.GetData(), OpBytes.Num(), NextFrame, OldCount, State.Opacity.GetData(), OutError))
			{
				return false;
			}
			LastProfile.OpacityMs = (FPlatformTime::Seconds() - T0) * 1000.0;
		}
		if (bHasFullAttr)
		{
			const double T0 = FPlatformTime::Seconds();
			if (!DecodeFullAttrPacket(
				FullBytes.GetData(), FullBytes.Num(), NextFrame, OldCount, State.RestCoeffs,
				State.LogScale.GetData(), State.SHDC.GetData(), State.SHRest.GetData(), OutError))
			{
				return false;
			}
			LastProfile.FullAttrMs = (FPlatformTime::Seconds() - T0) * 1000.0;
		}
	}

	// 4. Regional full attributes (RFA1)
	if (bHasRegFull)
	{
		const double T0 = FPlatformTime::Seconds();
		if (!DecodeRegionalFullPacket(RegBytes, NextFrame, OldCount, OutError))
		{
			return false;
		}
		LastProfile.RegFullMs = (FPlatformTime::Seconds() - T0) * 1000.0;
	}

	// 5. Birth attributes (if any)
	if (BirthCount > 0)
	{
		TArray<uint8> BirthBytes;
		const FString BirthPath = FPaths::Combine(Directory, FString::Printf(TEXT("birth_%03d.bin"), NextFrame));
		if (!FFileHelper::LoadFileToArray(BirthBytes, *BirthPath) ||
			!DecodeBirthPacket(BirthBytes, OldCount, BirthCount, BirthSources, BirthXYZ, BirthRotation, OutError))
		{
			return false;
		}
	}

	// 6. Opacity update (if after_births)
	if (bHasOpacity && !bOpacityBeforeBirths)
	{
		const double T0 = FPlatformTime::Seconds();
		if (!DecodeOpacityPacket(OpBytes.GetData(), OpBytes.Num(), NextFrame, OldCount, State.Opacity.GetData(), OutError))
		{
			return false;
		}
		LastProfile.OpacityMs = (FPlatformTime::Seconds() - T0) * 1000.0;
	}

	return true;
}

bool FAdaShareGSStreamDecoder::SeekToFrame(int32 TargetFrame, FString& OutError)
{
	if (!bIsOpen)
	{
		OutError = TEXT("Stream decoder is not open");
		return false;
	}
	if (TargetFrame < FirstFrame || TargetFrame > LastFrame)
	{
		OutError = FString::Printf(TEXT("Requested frame %d out of range [%d, %d]"), TargetFrame, FirstFrame, LastFrame);
		return false;
	}
	if (TargetFrame < State.FrameIndex)
	{
		ResetToInitialFrame();
	}
	while (State.FrameIndex < TargetFrame)
	{
		if (!StepNextFrame(OutError))
		{
			return false;
		}
	}
	return true;
}

void FAdaShareGSStreamDecoder::BuildDynamicFrame(FGaussianDynamicFrameData& OutFrame) const
{
	// Recycled streaming frames retain their large packing buffers.
	OutFrame.SplatCount = 0;
	OutFrame.SHBands = 0;
	OutFrame.LocalBounds.Init();
	if (!bIsOpen || State.SplatCount <= 0)
	{
		return;
	}

	const int32 SplatCount = State.SplatCount;
	const int32 RestCoeffs = State.RestCoeffs;
	const int32 TotalSHCoeffs = (SHBands > 0) ? (RestCoeffs + 1) : 0;

	OutFrame.SplatCount = SplatCount;
	OutFrame.SHBands = SHBands;
	OutFrame.FloatSplatData.SetNumUninitialized(SplatCount * GaussianSplattingConstants::FloatSplatStride, EAllowShrinking::No);
	if (TotalSHCoeffs > 0)
	{
		OutFrame.SHData.SetNumUninitialized(SplatCount * TotalSHCoeffs * 3 * static_cast<int32>(sizeof(FFloat16)), EAllowShrinking::No);
	}
	else { OutFrame.SHData.Reset(); }

	float* OutFloatPtr = reinterpret_cast<float*>(OutFrame.FloatSplatData.GetData());
	FFloat16* OutSHPtr = (TotalSHCoeffs > 0) ? reinterpret_cast<FFloat16*>(OutFrame.SHData.GetData()) : nullptr;

	const float* XyzPtr = State.XYZ.GetData();
	const float* RotPtr = State.Rotation.GetData();
	const float* LogScalePtr = State.LogScale.GetData();
	const float* OpacityPtr = State.Opacity.GetData();
	const float* SHDCPtr = State.SHDC.GetData();
	const float* SHRestPtr = State.SHRest.GetData();

	constexpr int32 BatchSize = 2048;
	const int32 BatchCount = FMath::DivideAndRoundUp(SplatCount, BatchSize);
	TArray<FBox> BatchBounds;
	BatchBounds.SetNum(BatchCount);
	for (FBox& B : BatchBounds) B.Init();

	ParallelFor(BatchCount, [&](int32 Batch)
	{
		const int32 First = Batch * BatchSize;
		const int32 End = FMath::Min(First + BatchSize, SplatCount);
		FBox LocalBox(ForceInit);
		constexpr float MetersToUE = 100.0f;

		for (int32 i = First; i < End; ++i)
		{
			// PLY (X-right, Y-down, Z-forward, m) -> UE (X-forward, Y-right, Z-up, cm)
			const float PlyX = XyzPtr[i * 3 + 0];
			const float PlyY = XyzPtr[i * 3 + 1];
			const float PlyZ = XyzPtr[i * 3 + 2];
			const float PosX = PlyZ * MetersToUE;
			const float PosY = PlyX * MetersToUE;
			const float PosZ = -PlyY * MetersToUE;
			LocalBox += FVector(PosX, PosY, PosZ);

			// PLY quaternion (w, x, y, z) -> UE quaternion (x, y, z, w)
			const float QW = RotPtr[i * 4 + 0];
			const float QX = RotPtr[i * 4 + 1];
			const float QY = RotPtr[i * 4 + 2];
			const float QZ = RotPtr[i * 4 + 3];
			const FQuat4f NormRot = GaussianSplattingUtils::NormalizeQuat(FQuat4f(-QZ, -QX, QY, QW));

			const float ScaleX = FMath::Exp(LogScalePtr[i * 3 + 2]) * MetersToUE;
			const float ScaleY = FMath::Exp(LogScalePtr[i * 3 + 0]) * MetersToUE;
			const float ScaleZ = FMath::Exp(LogScalePtr[i * 3 + 1]) * MetersToUE;
			const float Opacity = GaussianSplattingUtils::Sigmoid(OpacityPtr[i]);

			const FVector3f SHDC(SHDCPtr[i * 3 + 0], SHDCPtr[i * 3 + 1], SHDCPtr[i * 3 + 2]);
			const FVector3f BaseColor = GaussianSplattingUtils::SHDCToColor(SHDC);

			float* Dst = OutFloatPtr + static_cast<int64>(i) * 16;
			Dst[0] = PosX;
			Dst[1] = PosY;
			Dst[2] = PosZ;
			Dst[3] = Opacity;
			Dst[4] = NormRot.X;
			Dst[5] = NormRot.Y;
			Dst[6] = NormRot.Z;
			Dst[7] = NormRot.W;
			Dst[8] = ScaleX;
			Dst[9] = ScaleY;
			Dst[10] = ScaleZ;
			Dst[11] = 0.0f;
			Dst[12] = BaseColor.X;
			Dst[13] = BaseColor.Y;
			Dst[14] = BaseColor.Z;
			Dst[15] = 0.0f;

			if (OutSHPtr)
			{
				FFloat16* DstSH = OutSHPtr + static_cast<int64>(i) * TotalSHCoeffs * 3;
				DstSH[0] = FFloat16(SHDC.X);
				DstSH[1] = FFloat16(SHDC.Y);
				DstSH[2] = FFloat16(SHDC.Z);
				const float* SrcRest = SHRestPtr + static_cast<int64>(i) * RestCoeffs * 3;
				for (int32 k = 0; k < RestCoeffs * 3; ++k)
				{
					DstSH[3 + k] = FFloat16(SrcRest[k]);
				}
			}
		}

		BatchBounds[Batch] = LocalBox;
	}, EParallelForFlags::BackgroundPriority);

	FBox CombinedBounds(ForceInit);
	for (const FBox& B : BatchBounds)
	{
		if (B.IsValid) CombinedBounds += B;
	}
	OutFrame.LocalBounds = CombinedBounds;
}

FString FAdaShareGSStreamDecoder::ComputeRawStateDigestHex() const
{
	AdaShareGSCompression::FSHA256Hasher Hasher;
	const int64 N = State.SplatCount;
	const int64 R = State.RestCoeffs;

	auto HashField = [&](const TCHAR* Name, const TArray<int64>& Shape, const TArray<float>& Data)
	{
		HashAscii(Hasher, Name);
		HashAscii(Hasher, FormatPythonShape(Shape));
		Hasher.Update(Data.GetData(), static_cast<int64>(Data.Num()) * sizeof(float));
	};

	HashField(TEXT("xyz"), { N, 3 }, State.XYZ);
	HashField(TEXT("rotation"), { N, 4 }, State.Rotation);
	HashField(TEXT("logscale"), { N, 3 }, State.LogScale);
	HashField(TEXT("opacity"), { N, 1 }, State.Opacity);
	HashField(TEXT("sh_dc"), { N, 1, 3 }, State.SHDC);
	HashField(TEXT("sh_rest"), { N, R, 3 }, State.SHRest);
	return Hasher.FinalizeHex();
}

FString FAdaShareGSStreamDecoder::ComputeDecodedStateDigestHex() const
{
	AdaShareGSCompression::FSHA256Hasher Hasher;
	const int64 FrameIdx64 = State.FrameIndex;
	Hasher.Update(&FrameIdx64, sizeof(FrameIdx64));

	const int64 N = State.SplatCount;
	const int64 P = State.Parents.Num();

	auto HashTensor = [&](const TArray<int64>& Shape, const void* Ptr, int64 Bytes)
	{
		HashAscii(Hasher, FormatPythonShape(Shape));
		Hasher.Update(Ptr, Bytes);
	};

	HashTensor({ N, 3 }, State.XYZ.GetData(), N * 3 * sizeof(float));
	HashTensor({ N, 4 }, State.Rotation.GetData(), N * 4 * sizeof(float));
	HashTensor({ N }, State.Owner.GetData(), N * sizeof(int64));
	HashTensor({ P }, State.Parents.GetData(), P * sizeof(int64));

	if (State.SpatialDepth > 0 && State.Paths.Num() == N * State.SpatialDepth)
	{
		HashTensor({ N, State.SpatialDepth }, State.Paths.GetData(), static_cast<int64>(State.Paths.Num()) * sizeof(int64));
		HashTensor({ P }, State.Opened.GetData(), P * sizeof(uint8));
	}
	if (bHasSpatialCenters)
	{
		const int64 CenterRows = SpatialCenters.Num() / 3;
		HashAscii(Hasher, TEXT("previous_decoded_position_routing_v1"));
		HashTensor({ CenterRows, 3 }, SpatialCenters.GetData(), static_cast<int64>(SpatialCenters.Num()) * sizeof(float));
	}
	if (bHasSupportBall)
	{
		const int64 NumLeaves = SpatialLeafNodes.Num();
		HashAscii(Hasher, TEXT("nearest_supported_leaf_routing_v1"));
		HashTensor({ 4 }, SupportBall, 4 * sizeof(double));
		HashTensor({ NumLeaves, 3 }, SpatialLeafCenters.GetData(), static_cast<int64>(SpatialLeafCenters.Num()) * sizeof(float));
		HashTensor({ NumLeaves }, SpatialLeafNodes.GetData(), NumLeaves * sizeof(int64));
	}
	return Hasher.FinalizeHex();
}
