#pragma once

#include "CoreMinimal.h"

namespace AdaShareGSCompression
{
	/** Compute standard IEEE CRC32 (matches Python zlib.crc32). */
	uint32 ComputeCRC32(const uint8* Data, int64 Size, uint32 Initial = 0);

	/** Compute SHA-256 digest (32 bytes, matches Python hashlib.sha256). */
	void ComputeSHA256(const uint8* Data, int64 Size, uint8 OutDigest[32]);

	/** Incremental SHA-256 hasher (matches Python hashlib.sha256). */
	struct FSHA256Hasher
	{
		FSHA256Hasher();
		void Update(const void* Data, int64 Size);
		void Finalize(uint8 OutDigest[32]);
		FString FinalizeHex();

	private:
		void ProcessBlock(const uint8 Block[64]);
		uint32 State[8];
		uint64 TotalBytes = 0;
		uint8 Buffer[64];
		uint32 BufferLen = 0;
	};

	/** Decompress a standard zlib stream (RFC 1950) with exact expected output length check. */
	bool DecompressZlib(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError);

	/** Decompress a raw Deflate stream (RFC 1951, used by ZIP method 8). */
	bool DecompressDeflateRaw(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError);

	/** Decompress a ZIP method-14 LZMA1 stream (2B version + 2B propSize + 5B props + raw LZMA1). */
	bool DecompressZipLzma1(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError);

	/** Decompress an XZ stream (LZMA2 filter, used by SVX1 / OVX1 / SPL* packets). */
	bool DecompressXZ(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError);
}
