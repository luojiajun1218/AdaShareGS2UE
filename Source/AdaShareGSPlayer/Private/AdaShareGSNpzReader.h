#pragma once

#include "CoreMinimal.h"

struct FAdaShareGSNpyArray
{
	FString Descr;
	TArray<int64> Shape;
	TArray<uint8> Data;

	int64 NumElements() const
	{
		int64 Total = 1;
		for (int64 Dim : Shape)
		{
			Total *= Dim;
		}
		return Total;
	}

	int32 ElementSize() const;
	bool IsFloat32() const { return Descr == TEXT("<f4") || Descr == TEXT("=f4") || Descr == TEXT("f4"); }
	bool IsFloat64() const { return Descr == TEXT("<f8") || Descr == TEXT("=f8") || Descr == TEXT("f8"); }
	bool IsInt64() const { return Descr == TEXT("<i8") || Descr == TEXT("=i8") || Descr == TEXT("i8"); }
	bool IsInt32() const { return Descr == TEXT("<i4") || Descr == TEXT("=i4") || Descr == TEXT("i4"); }
	bool IsUInt8() const { return Descr == TEXT("|u1") || Descr == TEXT("<u1") || Descr == TEXT("u1"); }
	bool IsBool() const { return Descr == TEXT("|b1") || Descr == TEXT("b1"); }

	const float* AsFloat32() const { return reinterpret_cast<const float*>(Data.GetData()); }
	const double* AsFloat64() const { return reinterpret_cast<const double*>(Data.GetData()); }
	const int64* AsInt64() const { return reinterpret_cast<const int64*>(Data.GetData()); }
	const int32* AsInt32() const { return reinterpret_cast<const int32*>(Data.GetData()); }
	const uint8* AsUInt8() const { return Data.GetData(); }

	bool ReadScalarInt64(int64& OutValue) const;
	bool ReadScalarDouble(double& OutValue) const;
};

namespace AdaShareGSNpz
{
	/** Parse a single NumPy .npy binary buffer (v1.0/v2.0/v3.0, C-contiguous). */
	bool ParseNpyBuffer(const uint8* Buffer, int64 Size, FAdaShareGSNpyArray& OutArray, FString& OutError);

	/** Load all .npy arrays from a .npz archive (supports Stored, Deflate, LZMA1, and ZIP64). */
	bool LoadNpzFile(const FString& FilePath, TMap<FString, FAdaShareGSNpyArray>& OutArrays, FString& OutError);
}
