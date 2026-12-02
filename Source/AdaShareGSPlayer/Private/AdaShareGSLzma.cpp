#include "AdaShareGSLzma.h"

THIRD_PARTY_INCLUDES_START
#include <zlib.h>
THIRD_PARTY_INCLUDES_END

namespace AdaShareGSCompression
{
	// =========================================================================
	// CRC32 & SHA-256
	// =========================================================================

	uint32 ComputeCRC32(const uint8* Data, int64 Size, uint32 Initial)
	{
		uLong Crc = static_cast<uLong>(Initial);
		int64 Remaining = Size;
		const uint8* Ptr = Data;
		while (Remaining > 0)
		{
			const uInt Chunk = static_cast<uInt>(FMath::Min<int64>(Remaining, 1ll << 30));
			Crc = ::crc32(Crc, Ptr, Chunk);
			Ptr += Chunk;
			Remaining -= Chunk;
		}
		return static_cast<uint32>(Crc);
	}

	namespace
	{
		constexpr uint32 SHA256_K[64] = {
			0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
			0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
			0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
			0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
			0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
			0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
			0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
			0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
		};

		FORCEINLINE uint32 RotR32(uint32 X, uint32 N) { return (X >> N) | (X << (32u - N)); }
	}

	FSHA256Hasher::FSHA256Hasher()
	{
		State[0] = 0x6a09e667u;
		State[1] = 0xbb67ae85u;
		State[2] = 0x3c6ef372u;
		State[3] = 0xa54ff53au;
		State[4] = 0x510e527fu;
		State[5] = 0x9b05688cu;
		State[6] = 0x1f83d9abu;
		State[7] = 0x5be0cd19u;
	}

	void FSHA256Hasher::ProcessBlock(const uint8 Block[64])
	{
		uint32 W[64];
		for (int32 i = 0; i < 16; ++i)
		{
			W[i] = (static_cast<uint32>(Block[i * 4 + 0]) << 24) |
			       (static_cast<uint32>(Block[i * 4 + 1]) << 16) |
			       (static_cast<uint32>(Block[i * 4 + 2]) << 8)  |
			        static_cast<uint32>(Block[i * 4 + 3]);
		}
		for (int32 i = 16; i < 64; ++i)
		{
			const uint32 S0 = RotR32(W[i - 15], 7) ^ RotR32(W[i - 15], 18) ^ (W[i - 15] >> 3);
			const uint32 S1 = RotR32(W[i - 2], 17) ^ RotR32(W[i - 2], 19) ^ (W[i - 2] >> 10);
			W[i] = W[i - 16] + S0 + W[i - 7] + S1;
		}

		uint32 A = State[0], B = State[1], C = State[2], D = State[3];
		uint32 E = State[4], F = State[5], G = State[6], H = State[7];

		for (int32 i = 0; i < 64; ++i)
		{
			const uint32 S1 = RotR32(E, 6) ^ RotR32(E, 11) ^ RotR32(E, 25);
			const uint32 Ch = (E & F) ^ ((~E) & G);
			const uint32 Temp1 = H + S1 + Ch + SHA256_K[i] + W[i];
			const uint32 S0 = RotR32(A, 2) ^ RotR32(A, 13) ^ RotR32(A, 22);
			const uint32 Maj = (A & B) ^ (A & C) ^ (B & C);
			const uint32 Temp2 = S0 + Maj;

			H = G; G = F; F = E; E = D + Temp1;
			D = C; C = B; B = A; A = Temp1 + Temp2;
		}

		State[0] += A; State[1] += B; State[2] += C; State[3] += D;
		State[4] += E; State[5] += F; State[6] += G; State[7] += H;
	}

	void FSHA256Hasher::Update(const void* Data, int64 Size)
	{
		if (Size <= 0 || !Data) return;
		const uint8* Ptr = static_cast<const uint8*>(Data);
		TotalBytes += static_cast<uint64>(Size);

		if (BufferLen > 0)
		{
			const uint32 Need = 64u - BufferLen;
			const uint32 Copy = static_cast<uint32>(FMath::Min<int64>(Size, Need));
			FMemory::Memcpy(Buffer + BufferLen, Ptr, Copy);
			BufferLen += Copy;
			Ptr += Copy;
			Size -= Copy;
			if (BufferLen == 64u)
			{
				ProcessBlock(Buffer);
				BufferLen = 0;
			}
		}

		while (Size >= 64)
		{
			ProcessBlock(Ptr);
			Ptr += 64;
			Size -= 64;
		}

		if (Size > 0)
		{
			FMemory::Memcpy(Buffer, Ptr, static_cast<size_t>(Size));
			BufferLen = static_cast<uint32>(Size);
		}
	}

	void FSHA256Hasher::Finalize(uint8 OutDigest[32])
	{
		const uint64 TotalBits = TotalBytes * 8ull;
		uint8 PadByte = 0x80;
		Update(&PadByte, 1);
		uint8 Zero = 0;
		while (BufferLen != 56u)
		{
			Update(&Zero, 1);
		}
		uint8 LenBytes[8];
		for (int32 i = 0; i < 8; ++i)
		{
			LenBytes[i] = static_cast<uint8>((TotalBits >> (56 - i * 8)) & 0xFFu);
		}
		Update(LenBytes, 8);

		for (int32 i = 0; i < 8; ++i)
		{
			OutDigest[i * 4 + 0] = static_cast<uint8>((State[i] >> 24) & 0xFFu);
			OutDigest[i * 4 + 1] = static_cast<uint8>((State[i] >> 16) & 0xFFu);
			OutDigest[i * 4 + 2] = static_cast<uint8>((State[i] >> 8) & 0xFFu);
			OutDigest[i * 4 + 3] = static_cast<uint8>(State[i] & 0xFFu);
		}
	}

	FString FSHA256Hasher::FinalizeHex()
	{
		uint8 Digest[32];
		Finalize(Digest);
		FString Hex;
		Hex.Reserve(64);
		static const TCHAR* Digits = TEXT("0123456789abcdef");
		for (int32 i = 0; i < 32; ++i)
		{
			Hex.AppendChar(Digits[(Digest[i] >> 4) & 0xF]);
			Hex.AppendChar(Digits[Digest[i] & 0xF]);
		}
		return Hex;
	}

	void ComputeSHA256(const uint8* Data, int64 Size, uint8 OutDigest[32])
	{
		FSHA256Hasher Hasher;
		Hasher.Update(Data, Size);
		Hasher.Finalize(OutDigest);
	}

	// =========================================================================
	// Zlib / Raw Deflate
	// =========================================================================

	namespace
	{
		bool DecompressZlibInternal(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, int32 WindowBits, TArray<uint8>& OutData, FString& OutError)
		{
			if (InputSize < 0 || ExpectedOutputSize < 0 || ExpectedOutputSize > 512ll * 1024 * 1024)
			{
				OutError = TEXT("Invalid zlib stream size");
				return false;
			}
			OutData.SetNumUninitialized(static_cast<int32>(ExpectedOutputSize));
			if (ExpectedOutputSize == 0 && InputSize == 0)
			{
				return true;
			}

			z_stream Stream{};
			if (inflateInit2(&Stream, WindowBits) != Z_OK)
			{
				OutError = TEXT("inflateInit2 failed");
				return false;
			}

			int64 InOffset = 0;
			int64 OutOffset = 0;
			int32 Status = Z_OK;
			uint8 ExtraByte = 0;

			while (Status == Z_OK)
			{
				if (Stream.avail_in == 0 && InOffset < InputSize)
				{
					const uInt Chunk = static_cast<uInt>(FMath::Min<int64>(InputSize - InOffset, 1ll << 30));
					Stream.next_in = const_cast<Bytef*>(Input + InOffset);
					Stream.avail_in = Chunk;
					InOffset += Chunk;
				}
				if (Stream.avail_out == 0)
				{
					if (OutOffset < ExpectedOutputSize)
					{
						const uInt Chunk = static_cast<uInt>(FMath::Min<int64>(ExpectedOutputSize - OutOffset, 1ll << 30));
						Stream.next_out = OutData.GetData() + OutOffset;
						Stream.avail_out = Chunk;
						OutOffset += Chunk;
					}
					else
					{
						Stream.next_out = &ExtraByte;
						Stream.avail_out = 1;
					}
				}
				Status = inflate(&Stream, Z_NO_FLUSH);
				if (Status == Z_OK && Stream.next_out == &ExtraByte + 1)
				{
					inflateEnd(&Stream);
					OutError = TEXT("Decompressed zlib data exceeds expected length");
					return false;
				}
			}

			const int64 ActualOut = static_cast<int64>(Stream.total_out);
			const int64 Unconsumed = static_cast<int64>(Stream.avail_in) + (InputSize - InOffset);
			inflateEnd(&Stream);

			if (Status != Z_STREAM_END)
			{
				OutError = FString::Printf(TEXT("zlib inflate failed with code %d"), Status);
				return false;
			}
			if (ActualOut != ExpectedOutputSize)
			{
				OutError = FString::Printf(TEXT("zlib output length mismatch: got %lld, expected %lld"), ActualOut, ExpectedOutputSize);
				return false;
			}
			if (Unconsumed != 0)
			{
				OutError = FString::Printf(TEXT("zlib stream has %lld trailing bytes"), Unconsumed);
				return false;
			}
			return true;
		}
	}

	bool DecompressZlib(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError)
	{
		return DecompressZlibInternal(Input, InputSize, ExpectedOutputSize, MAX_WBITS, OutData, OutError);
	}

	bool DecompressDeflateRaw(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError)
	{
		return DecompressZlibInternal(Input, InputSize, ExpectedOutputSize, -MAX_WBITS, OutData, OutError);
	}

	// =========================================================================
	// Self-contained LZMA1 + LZMA2 + XZ Decoder (pure C++, zero external deps)
	// =========================================================================

	namespace
	{
		constexpr uint32 kNumBitModelTotalBits = 11u;
		constexpr uint32 kBitModelTotal = 1u << kNumBitModelTotalBits;
		constexpr uint32 kNumMoveBits = 5u;
		constexpr uint32 kTopValue = 1u << 24u;
		constexpr uint32 kNumStates = 12u;
		constexpr uint32 kNumPosBitsMax = 4u;
		constexpr uint32 kNumPosStatesMax = 1u << kNumPosBitsMax;
		constexpr uint32 kNumLenToPosStates = 4u;
		constexpr uint32 kMatchMinLen = 2u;
		constexpr uint32 kNumPosSlotBits = 6u;
		constexpr uint32 kStartPosModelIndex = 4u;
		constexpr uint32 kEndPosModelIndex = 14u;
		constexpr uint32 kNumFullDistances = 1u << (kEndPosModelIndex / 2u);
		constexpr uint32 kNumAlignBits = 4u;

		struct FLzmaRangeDecoder
		{
			const uint8* Src = nullptr;
			int64 SrcPos = 0;
			int64 SrcSize = 0;
			uint32 Range = 0xFFFFFFFFu;
			uint32 Code = 0u;
			bool bCorrupt = false;

			bool Init(const uint8* InSrc, int64 InSize)
			{
				Src = InSrc;
				SrcPos = 0;
				SrcSize = InSize;
				Range = 0xFFFFFFFFu;
				Code = 0u;
				bCorrupt = false;
				if (InSize < 5 || Src[0] != 0)
				{
					bCorrupt = true;
					return false;
				}
				Code = (static_cast<uint32>(Src[1]) << 24) |
				       (static_cast<uint32>(Src[2]) << 16) |
				       (static_cast<uint32>(Src[3]) << 8)  |
				        static_cast<uint32>(Src[4]);
				SrcPos = 5;
				return true;
			}

			FORCEINLINE void Normalize()
			{
				if (Range < kTopValue)
				{
					Range <<= 8;
					if (SrcPos < SrcSize)
					{
						Code = (Code << 8) | Src[SrcPos++];
					}
					else
					{
						bCorrupt = true;
					}
				}
			}

			FORCEINLINE uint32 DecodeBit(uint16& Prob)
			{
				Normalize();
				const uint32 Bound = (Range >> kNumBitModelTotalBits) * Prob;
				if (Code < Bound)
				{
					Range = Bound;
					Prob = static_cast<uint16>(Prob + ((kBitModelTotal - Prob) >> kNumMoveBits));
					return 0u;
				}
				Range -= Bound;
				Code -= Bound;
				Prob = static_cast<uint16>(Prob - (Prob >> kNumMoveBits));
				return 1u;
			}

			FORCEINLINE uint32 DecodeDirectBits(int32 NumBits)
			{
				uint32 Result = 0;
				for (int32 i = 0; i < NumBits; ++i)
				{
					Normalize();
					Range >>= 1;
					Code -= Range;
					const uint32 Mask = 0u - (Code >> 31);
					Code += Range & Mask;
					Result = (Result << 1) | (1u - (Mask & 1u));
				}
				return Result;
			}

			FORCEINLINE uint32 DecodeBitTree(uint16* Probs, int32 NumBits)
			{
				uint32 M = 1u;
				for (int32 i = 0; i < NumBits; ++i)
				{
					M = (M << 1) | DecodeBit(Probs[M]);
				}
				return M - (1u << NumBits);
			}

			FORCEINLINE uint32 DecodeReverseBitTree(uint16* Probs, int32 NumBits)
			{
				uint32 M = 1u;
				uint32 Symbol = 0u;
				for (int32 i = 0; i < NumBits; ++i)
				{
					const uint32 Bit = DecodeBit(Probs[M]);
					M = (M << 1) | Bit;
					Symbol |= (Bit << i);
				}
				return Symbol;
			}
		};

		struct FLzmaLenDecoder
		{
			uint16 Choice = 0;
			uint16 Choice2 = 0;
			uint16 Low[kNumPosStatesMax][8];
			uint16 Mid[kNumPosStatesMax][8];
			uint16 High[256];

			void Reset()
			{
				Choice = kBitModelTotal / 2;
				Choice2 = kBitModelTotal / 2;
				for (uint32 i = 0; i < kNumPosStatesMax; ++i)
				{
					for (uint32 j = 0; j < 8; ++j)
					{
						Low[i][j] = kBitModelTotal / 2;
						Mid[i][j] = kBitModelTotal / 2;
					}
				}
				for (uint32 i = 0; i < 256; ++i)
				{
					High[i] = kBitModelTotal / 2;
				}
			}

			FORCEINLINE uint32 Decode(FLzmaRangeDecoder& Rd, uint32 PosState)
			{
				if (Rd.DecodeBit(Choice) == 0u)
				{
					return Rd.DecodeBitTree(Low[PosState], 3);
				}
				if (Rd.DecodeBit(Choice2) == 0u)
				{
					return 8u + Rd.DecodeBitTree(Mid[PosState], 3);
				}
				return 16u + Rd.DecodeBitTree(High, 8);
			}
		};

		struct FLzmaDecoderState
		{
			uint32 Lc = 3;
			uint32 Lp = 0;
			uint32 Pb = 2;
			bool bHasProps = false;

			uint32 State = 0;
			uint32 Rep0 = 0, Rep1 = 0, Rep2 = 0, Rep3 = 0;

			uint16 IsMatch[kNumStates][kNumPosStatesMax];
			uint16 IsRep[kNumStates];
			uint16 IsRepG0[kNumStates];
			uint16 IsRepG1[kNumStates];
			uint16 IsRepG2[kNumStates];
			uint16 IsRep0Long[kNumStates][kNumPosStatesMax];
			uint16 PosSlot[kNumLenToPosStates][1 << kNumPosSlotBits];
			uint16 SpecPos[kNumFullDistances]; // indices 1..114 used
			uint16 Align[1 << kNumAlignBits];
			FLzmaLenDecoder MatchLen;
			FLzmaLenDecoder RepLen;
			TArray<uint16> LitProbs;

			bool SetProps(uint8 PropByte)
			{
				if (PropByte >= 225)
				{
					return false;
				}
				Lc = PropByte % 9;
				uint32 Rem = PropByte / 9;
				Lp = Rem % 5;
				Pb = Rem / 5;
				if (Lc + Lp > 4 && false) // Note: LZMA1 allows lc<=8, lp<=4; LZMA2 requires lc+lp<=4
				{
					return false;
				}
				bHasProps = true;
				LitProbs.SetNumUninitialized((1 << (Lc + Lp)) * 0x300);
				return true;
			}

			void ResetState()
			{
				State = 0;
				Rep0 = Rep1 = Rep2 = Rep3 = 0;
				constexpr uint16 InitProb = kBitModelTotal / 2;
				for (uint32 i = 0; i < kNumStates; ++i)
				{
					IsRep[i] = InitProb;
					IsRepG0[i] = InitProb;
					IsRepG1[i] = InitProb;
					IsRepG2[i] = InitProb;
					for (uint32 j = 0; j < kNumPosStatesMax; ++j)
					{
						IsMatch[i][j] = InitProb;
						IsRep0Long[i][j] = InitProb;
					}
				}
				for (uint32 i = 0; i < kNumLenToPosStates; ++i)
				{
					for (uint32 j = 0; j < (1u << kNumPosSlotBits); ++j)
					{
						PosSlot[i][j] = InitProb;
					}
				}
				for (uint32 i = 0; i < kNumFullDistances; ++i)
				{
					SpecPos[i] = InitProb;
				}
				for (uint32 i = 0; i < (1u << kNumAlignBits); ++i)
				{
					Align[i] = InitProb;
				}
				MatchLen.Reset();
				RepLen.Reset();
				for (uint16& P : LitProbs)
				{
					P = InitProb;
				}
			}

			bool DecodeChunk(
				FLzmaRangeDecoder& Rd,
				uint8* OutBuf,
				int64& OutPos,
				int64 OutLimit,
				int64 DictResetPos,
				bool bAllowEOS,
				FString& OutError)
			{
				const uint32 PosMask = (1u << Pb) - 1u;
				const uint32 LpMask = (1u << Lp) - 1u;
				uint16* LitBase = LitProbs.GetData();

				while (OutPos < OutLimit)
				{
					if (Rd.bCorrupt)
					{
						OutError = TEXT("LZMA range decoder ran past input");
						return false;
					}

					const uint32 DictPos = static_cast<uint32>(OutPos - DictResetPos);
					const uint32 PosState = DictPos & PosMask;

					if (Rd.DecodeBit(IsMatch[State][PosState]) == 0u)
					{
						// Literal
						const uint8 PrevByte = (OutPos > DictResetPos) ? OutBuf[OutPos - 1] : 0;
						const uint32 LitState = ((DictPos & LpMask) << Lc) + (PrevByte >> (8u - Lc));
						uint16* Probs = LitBase + LitState * 0x300u;

						uint32 Symbol = 1u;
						if (State >= 7u)
						{
							if (static_cast<int64>(Rep0) + 1 > (OutPos - DictResetPos))
							{
								OutError = TEXT("LZMA invalid rep0 distance in literal");
								return false;
							}
							uint8 MatchByte = OutBuf[OutPos - static_cast<int64>(Rep0) - 1];
							do
							{
								const uint32 MatchBit = (MatchByte >> 7) & 1u;
								MatchByte = static_cast<uint8>(MatchByte << 1);
								const uint32 Bit = Rd.DecodeBit(Probs[((1u + MatchBit) << 8) + Symbol]);
								Symbol = (Symbol << 1) | Bit;
								if (MatchBit != Bit)
								{
									while (Symbol < 0x100u)
									{
										Symbol = (Symbol << 1) | Rd.DecodeBit(Probs[Symbol]);
									}
									break;
								}
							} while (Symbol < 0x100u);
						}
						else
						{
							while (Symbol < 0x100u)
							{
								Symbol = (Symbol << 1) | Rd.DecodeBit(Probs[Symbol]);
							}
						}

						OutBuf[OutPos++] = static_cast<uint8>(Symbol - 0x100u);
						State = (State < 4u) ? 0u : ((State < 10u) ? (State - 3u) : (State - 6u));
					}
					else
					{
						uint32 Len = 0;
						if (Rd.DecodeBit(IsRep[State]) != 0u)
						{
							// Repeated match
							if (Rd.DecodeBit(IsRepG0[State]) == 0u)
							{
								if (Rd.DecodeBit(IsRep0Long[State][PosState]) == 0u)
								{
									// ShortRep (1 byte)
									if (static_cast<int64>(Rep0) + 1 > (OutPos - DictResetPos))
									{
										OutError = TEXT("LZMA invalid short-rep distance");
										return false;
									}
									OutBuf[OutPos] = OutBuf[OutPos - static_cast<int64>(Rep0) - 1];
									++OutPos;
									State = (State < 7u) ? 9u : 11u;
									continue;
								}
							}
							else
							{
								uint32 Dist;
								if (Rd.DecodeBit(IsRepG1[State]) == 0u)
								{
									Dist = Rep1;
								}
								else
								{
									if (Rd.DecodeBit(IsRepG2[State]) == 0u)
									{
										Dist = Rep2;
									}
									else
									{
										Dist = Rep3;
										Rep3 = Rep2;
									}
									Rep2 = Rep1;
								}
								Rep1 = Rep0;
								Rep0 = Dist;
							}

							Len = kMatchMinLen + RepLen.Decode(Rd, PosState);
							State = (State < 7u) ? 8u : 11u;
						}
						else
						{
							// New match
							Rep3 = Rep2;
							Rep2 = Rep1;
							Rep1 = Rep0;
							Len = kMatchMinLen + MatchLen.Decode(Rd, PosState);
							State = (State < 7u) ? 7u : 10u;

							const uint32 LenState = (Len - kMatchMinLen < kNumLenToPosStates)
								? (Len - kMatchMinLen)
								: (kNumLenToPosStates - 1u);
							const uint32 Slot = Rd.DecodeBitTree(PosSlot[LenState], kNumPosSlotBits);
							if (Slot < kStartPosModelIndex)
							{
								Rep0 = Slot;
							}
							else
							{
								const int32 NumDirectBits = static_cast<int32>((Slot >> 1) - 1u);
								uint32 Dist = (2u | (Slot & 1u)) << NumDirectBits;
								if (Slot < kEndPosModelIndex)
								{
									Dist += Rd.DecodeReverseBitTree(SpecPos + Dist - Slot, NumDirectBits);
								}
								else
								{
									Dist += Rd.DecodeDirectBits(NumDirectBits - static_cast<int32>(kNumAlignBits)) << kNumAlignBits;
									Dist += Rd.DecodeReverseBitTree(Align, kNumAlignBits);
									if (Dist == 0xFFFFFFFFu)
									{
										if (bAllowEOS)
										{
											Rd.Normalize();
											return true;
										}
										OutError = TEXT("Unexpected LZMA end-of-stream marker");
										return false;
									}
								}
								Rep0 = Dist;
							}
						}

						if (static_cast<int64>(Rep0) + 1 > (OutPos - DictResetPos))
						{
							OutError = TEXT("LZMA match distance out of range");
							return false;
						}
						if (OutPos + static_cast<int64>(Len) > OutLimit)
						{
							OutError = TEXT("LZMA match length exceeds output limit");
							return false;
						}
						for (uint32 i = 0; i < Len; ++i)
						{
							const uint8 ByteVal = OutBuf[OutPos - static_cast<int64>(Rep0) - 1];
							OutBuf[OutPos++] = ByteVal;
						}
					}
				}

				if (Rd.SrcPos < Rd.SrcSize)
				{
					Rd.Normalize();
				}
				return !Rd.bCorrupt;
			}
		};

		bool ReadXZVarint(const uint8* Data, int64 Size, int64& Pos, uint64& OutValue)
		{
			OutValue = 0;
			for (int32 i = 0; i < 9; ++i)
			{
				if (Pos >= Size) return false;
				const uint8 Byte = Data[Pos++];
				OutValue |= static_cast<uint64>(Byte & 0x7Fu) << (i * 7);
				if ((Byte & 0x80u) == 0u)
				{
					return true;
				}
			}
			return false;
		}
	}

	bool DecompressZipLzma1(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError)
	{
		// ZIP Method 14 header: 2B LZMA version + 2B props size (5) + 5B props (1B lc/lp/pb + 4B dict size)
		if (InputSize < 9 || ExpectedOutputSize < 0 || ExpectedOutputSize > 512ll * 1024 * 1024)
		{
			OutError = TEXT("Truncated or invalid ZIP LZMA1 stream");
			return false;
		}
		const uint16 PropsSize = static_cast<uint16>(Input[2]) | (static_cast<uint16>(Input[3]) << 8);
		if (PropsSize != 5)
		{
			OutError = FString::Printf(TEXT("Unsupported ZIP LZMA1 props size %u"), PropsSize);
			return false;
		}
		const uint8 PropByte = Input[4];

		FLzmaDecoderState Decoder;
		if (!Decoder.SetProps(PropByte))
		{
			OutError = TEXT("Invalid LZMA1 property byte");
			return false;
		}
		Decoder.ResetState();

		OutData.SetNumUninitialized(static_cast<int32>(ExpectedOutputSize));
		if (ExpectedOutputSize == 0)
		{
			return true;
		}

		FLzmaRangeDecoder Rd;
		if (!Rd.Init(Input + 9, InputSize - 9))
		{
			OutError = TEXT("Invalid LZMA1 range coder header");
			return false;
		}

		int64 OutPos = 0;
		if (!Decoder.DecodeChunk(Rd, OutData.GetData(), OutPos, ExpectedOutputSize, 0, true, OutError))
		{
			return false;
		}
		if (OutPos != ExpectedOutputSize)
		{
			OutError = FString::Printf(TEXT("ZIP LZMA1 output length mismatch: got %lld, expected %lld"), OutPos, ExpectedOutputSize);
			return false;
		}
		return true;
	}

	bool DecompressXZ(const uint8* Input, int64 InputSize, int64 ExpectedOutputSize, TArray<uint8>& OutData, FString& OutError)
	{
		if (InputSize < 32 || ExpectedOutputSize < 0 || ExpectedOutputSize > 512ll * 1024 * 1024)
		{
			OutError = TEXT("Truncated or invalid XZ stream");
			return false;
		}

		// Verify 6-byte XZ magic: FD 37 7A 58 5A 00
		static const uint8 XZMagic[6] = { 0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00 };
		if (FMemory::Memcmp(Input, XZMagic, 6) != 0)
		{
			OutError = TEXT("Invalid XZ stream magic");
			return false;
		}
		if (Input[6] != 0x00)
		{
			OutError = TEXT("Unsupported XZ stream flags");
			return false;
		}
		const uint8 CheckType = Input[7] & 0x0Fu;
		const uint32 StoredHeaderCRC =
			static_cast<uint32>(Input[8]) |
			(static_cast<uint32>(Input[9]) << 8) |
			(static_cast<uint32>(Input[10]) << 16) |
			(static_cast<uint32>(Input[11]) << 24);
		if (ComputeCRC32(Input + 6, 2) != StoredHeaderCRC)
		{
			OutError = TEXT("XZ stream header CRC32 mismatch");
			return false;
		}

		int32 CheckSize = 0;
		switch (CheckType)
		{
		case 0x00: CheckSize = 0; break;
		case 0x01: CheckSize = 4; break;
		case 0x04: CheckSize = 8; break;
		case 0x0A: CheckSize = 32; break;
		default:
			OutError = FString::Printf(TEXT("Unsupported XZ check type %u"), CheckType);
			return false;
		}

		// Verify XZ footer magic ("YZ") at the end of stream
		if (Input[InputSize - 2] != 0x59 || Input[InputSize - 1] != 0x5A)
		{
			OutError = TEXT("Invalid XZ stream footer magic");
			return false;
		}

		OutData.SetNumUninitialized(static_cast<int32>(ExpectedOutputSize));
		int64 OutPos = 0;
		int64 Pos = 12;

		FLzmaDecoderState Decoder;

		// Decode XZ blocks
		while (Pos < InputSize)
		{
			const uint8 HeaderSizeEncoded = Input[Pos];
			if (HeaderSizeEncoded == 0x00)
			{
				// Index reached -> all blocks decoded
				break;
			}

			const int64 BlockHeaderStart = Pos;
			const int64 BlockHeaderSize = (static_cast<int64>(HeaderSizeEncoded) + 1) * 4;
			if (BlockHeaderStart + BlockHeaderSize > InputSize)
			{
				OutError = TEXT("Truncated XZ block header");
				return false;
			}

			const uint32 StoredBlockCRC =
				static_cast<uint32>(Input[BlockHeaderStart + BlockHeaderSize - 4]) |
				(static_cast<uint32>(Input[BlockHeaderStart + BlockHeaderSize - 3]) << 8) |
				(static_cast<uint32>(Input[BlockHeaderStart + BlockHeaderSize - 2]) << 16) |
				(static_cast<uint32>(Input[BlockHeaderStart + BlockHeaderSize - 1]) << 24);
			if (ComputeCRC32(Input + BlockHeaderStart, BlockHeaderSize - 4) != StoredBlockCRC)
			{
				OutError = TEXT("XZ block header CRC32 mismatch");
				return false;
			}

			Pos = BlockHeaderStart + 1;
			const uint8 BlockFlags = Input[Pos++];
			const uint32 NumFilters = (BlockFlags & 0x03u) + 1u;
			if (NumFilters != 1u)
			{
				OutError = FString::Printf(TEXT("XZ block with %u filters is not supported (expected single LZMA2 filter)"), NumFilters);
				return false;
			}

			uint64 DummySize = 0;
			if ((BlockFlags & 0x40u) != 0u && !ReadXZVarint(Input, BlockHeaderStart + BlockHeaderSize - 4, Pos, DummySize))
			{
				OutError = TEXT("Corrupt XZ block compressed size");
				return false;
			}
			if ((BlockFlags & 0x80u) != 0u && !ReadXZVarint(Input, BlockHeaderStart + BlockHeaderSize - 4, Pos, DummySize))
			{
				OutError = TEXT("Corrupt XZ block uncompressed size");
				return false;
			}

			uint64 FilterId = 0, FilterPropsSize = 0;
			if (!ReadXZVarint(Input, BlockHeaderStart + BlockHeaderSize - 4, Pos, FilterId) ||
				!ReadXZVarint(Input, BlockHeaderStart + BlockHeaderSize - 4, Pos, FilterPropsSize))
			{
				OutError = TEXT("Corrupt XZ filter header");
				return false;
			}
			if (FilterId != 0x21ull || FilterPropsSize != 1ull)
			{
				OutError = FString::Printf(TEXT("Unsupported XZ filter ID 0x%llX"), FilterId);
				return false;
			}
			Pos = BlockHeaderStart + BlockHeaderSize;

			// Decode LZMA2 stream for this block
			const int64 BlockDataStart = Pos;
			int64 DictResetPos = OutPos;
			bool bBlockEnded = false;

			while (Pos < InputSize)
			{
				const uint8 Ctrl = Input[Pos++];
				if (Ctrl == 0x00)
				{
					bBlockEnded = true;
					break;
				}
				if (Ctrl == 0x01 || Ctrl == 0x02)
				{
					// Uncompressed LZMA2 chunk
					if (Pos + 2 > InputSize)
					{
						OutError = TEXT("Truncated LZMA2 uncompressed chunk header");
						return false;
					}
					const int64 UncompSize = ((static_cast<int64>(Input[Pos]) << 8) | Input[Pos + 1]) + 1;
					Pos += 2;
					if (Pos + UncompSize > InputSize || OutPos + UncompSize > ExpectedOutputSize)
					{
						OutError = TEXT("LZMA2 uncompressed chunk out of bounds");
						return false;
					}
					if (Ctrl == 0x01)
					{
						DictResetPos = OutPos;
					}
					FMemory::Memcpy(OutData.GetData() + OutPos, Input + Pos, static_cast<size_t>(UncompSize));
					Pos += UncompSize;
					OutPos += UncompSize;
				}
				else if ((Ctrl & 0x80u) != 0u)
				{
					// LZMA compressed chunk
					if (Pos + 4 > InputSize)
					{
						OutError = TEXT("Truncated LZMA2 compressed chunk header");
						return false;
					}
					const int64 UncompSize = ((static_cast<int64>(Ctrl & 0x1Fu) << 16) |
					                          (static_cast<int64>(Input[Pos]) << 8) |
					                           static_cast<int64>(Input[Pos + 1])) + 1;
					const int64 CompSize = ((static_cast<int64>(Input[Pos + 2]) << 8) |
					                         static_cast<int64>(Input[Pos + 3])) + 1;
					Pos += 4;

					const uint32 ResetMode = (Ctrl >> 5) & 0x03u;
					if (ResetMode >= 2u)
					{
						if (Pos >= InputSize)
						{
							OutError = TEXT("Truncated LZMA2 property byte");
							return false;
						}
						if (!Decoder.SetProps(Input[Pos++]))
						{
							OutError = TEXT("Invalid LZMA2 property byte");
							return false;
						}
					}
					if (ResetMode == 3u)
					{
						DictResetPos = OutPos;
					}
					if (ResetMode >= 1u)
					{
						if (!Decoder.bHasProps)
						{
							OutError = TEXT("LZMA2 state reset before properties set");
							return false;
						}
						Decoder.ResetState();
					}
					if (!Decoder.bHasProps)
					{
						OutError = TEXT("LZMA2 chunk missing properties");
						return false;
					}
					if (Pos + CompSize > InputSize || OutPos + UncompSize > ExpectedOutputSize)
					{
						OutError = TEXT("LZMA2 compressed chunk out of bounds");
						return false;
					}

					FLzmaRangeDecoder Rd;
					if (!Rd.Init(Input + Pos, CompSize))
					{
						OutError = TEXT("Invalid LZMA2 range decoder header");
						return false;
					}
					const int64 ChunkTarget = OutPos + UncompSize;
					if (!Decoder.DecodeChunk(Rd, OutData.GetData(), OutPos, ChunkTarget, DictResetPos, false, OutError))
					{
						return false;
					}
					if (OutPos != ChunkTarget || Rd.SrcPos != CompSize || Rd.Code != 0u)
					{
						OutError = TEXT("LZMA2 chunk length or range coder trailer mismatch");
						return false;
					}
					Pos += CompSize;
				}
				else
				{
					OutError = FString::Printf(TEXT("Invalid LZMA2 control byte 0x%02X"), Ctrl);
					return false;
				}
			}

			if (!bBlockEnded)
			{
				OutError = TEXT("XZ block terminated unexpectedly");
				return false;
			}

			// Align to 4-byte boundary after block compressed data
			const int64 BlockCompLen = Pos - BlockDataStart;
			const int64 Pad = (4 - (BlockCompLen & 3)) & 3;
			Pos += Pad;
			if (Pos + CheckSize > InputSize)
			{
				OutError = TEXT("Truncated XZ block check");
				return false;
			}
			Pos += CheckSize;
		}

		if (OutPos != ExpectedOutputSize)
		{
			OutError = FString::Printf(TEXT("XZ output length mismatch: got %lld, expected %lld"), OutPos, ExpectedOutputSize);
			return false;
		}
		return true;
	}
}
