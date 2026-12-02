#include "AdaShareGSNpzReader.h"
#include "AdaShareGSLzma.h"
#include "Async/ParallelFor.h"
#include "Misc/FileHelper.h"

int32 FAdaShareGSNpyArray::ElementSize() const
{
	if (Descr.Len() < 2) return 0;
	const FString Tail = Descr.Mid(Descr[0] == TEXT('<') || Descr[0] == TEXT('>') || Descr[0] == TEXT('=') || Descr[0] == TEXT('|') ? 2 : 1);
	const int32 Size = FCString::Atoi(*Tail);
	return Size > 0 ? Size : 0;
}

bool FAdaShareGSNpyArray::ReadScalarInt64(int64& OutValue) const
{
	if (NumElements() != 1) return false;
	if (IsInt64() && Data.Num() >= 8) { FMemory::Memcpy(&OutValue, Data.GetData(), 8); return true; }
	if (IsInt32() && Data.Num() >= 4) { int32 V = 0; FMemory::Memcpy(&V, Data.GetData(), 4); OutValue = V; return true; }
	if (IsUInt8() && Data.Num() >= 1) { OutValue = Data[0]; return true; }
	if ((Descr == TEXT("<u2") || Descr == TEXT("u2")) && Data.Num() >= 2) { uint16 V = 0; FMemory::Memcpy(&V, Data.GetData(), 2); OutValue = V; return true; }
	if ((Descr == TEXT("<u4") || Descr == TEXT("u4")) && Data.Num() >= 4) { uint32 V = 0; FMemory::Memcpy(&V, Data.GetData(), 4); OutValue = V; return true; }
	if ((Descr == TEXT("<u8") || Descr == TEXT("u8")) && Data.Num() >= 8) { uint64 V = 0; FMemory::Memcpy(&V, Data.GetData(), 8); OutValue = static_cast<int64>(V); return true; }
	if ((Descr == TEXT("<i2") || Descr == TEXT("i2")) && Data.Num() >= 2) { int16 V = 0; FMemory::Memcpy(&V, Data.GetData(), 2); OutValue = V; return true; }
	if ((Descr == TEXT("|i1") || Descr == TEXT("<i1") || Descr == TEXT("i1")) && Data.Num() >= 1) { OutValue = static_cast<int8>(Data[0]); return true; }
	return false;
}

bool FAdaShareGSNpyArray::ReadScalarDouble(double& OutValue) const
{
	if (NumElements() != 1) return false;
	if (IsFloat64() && Data.Num() >= 8) { FMemory::Memcpy(&OutValue, Data.GetData(), 8); return true; }
	if (IsFloat32() && Data.Num() >= 4) { float V = 0; FMemory::Memcpy(&V, Data.GetData(), 4); OutValue = V; return true; }
	return false;
}

namespace AdaShareGSNpz
{
	namespace
	{
		FORCEINLINE uint16 ReadU16LE(const uint8* P)
		{
			return static_cast<uint16>(P[0]) | (static_cast<uint16>(P[1]) << 8);
		}
		FORCEINLINE uint32 ReadU32LE(const uint8* P)
		{
			return static_cast<uint32>(P[0]) |
			       (static_cast<uint32>(P[1]) << 8) |
			       (static_cast<uint32>(P[2]) << 16) |
			       (static_cast<uint32>(P[3]) << 24);
		}
		FORCEINLINE uint64 ReadU64LE(const uint8* P)
		{
			return static_cast<uint64>(ReadU32LE(P)) | (static_cast<uint64>(ReadU32LE(P + 4)) << 32);
		}

		struct FZipEntryInfo
		{
			FString Name;
			uint16 Method = 0;
			uint32 ExpectedCRC = 0;
			uint64 CompSize = 0;
			uint64 UncompSize = 0;
			uint64 LocalHeaderOffset = 0;
		};
	}

	bool ParseNpyBuffer(const uint8* Buffer, int64 Size, FAdaShareGSNpyArray& OutArray, FString& OutError)
	{
		OutArray = FAdaShareGSNpyArray();
		if (Size < 10 || Buffer[0] != 0x93 || FMemory::Memcmp(Buffer + 1, "NUMPY", 5) != 0)
		{
			OutError = TEXT("Invalid NPY magic header");
			return false;
		}
		const uint8 Major = Buffer[6];
		const uint8 Minor = Buffer[7];
		int64 HeaderStart = 0;
		int64 HeaderLen = 0;
		if (Major == 1 && Minor == 0)
		{
			HeaderLen = ReadU16LE(Buffer + 8);
			HeaderStart = 10;
		}
		else if ((Major == 2 || Major == 3) && Minor == 0)
		{
			if (Size < 12)
			{
				OutError = TEXT("Truncated NPY v2/v3 header");
				return false;
			}
			HeaderLen = ReadU32LE(Buffer + 8);
			HeaderStart = 12;
		}
		else
		{
			OutError = FString::Printf(TEXT("Unsupported NPY version %u.%u"), Major, Minor);
			return false;
		}

		if (HeaderStart + HeaderLen > Size)
		{
			OutError = TEXT("NPY header length exceeds buffer size");
			return false;
		}

		const FUTF8ToTCHAR HeaderConv(reinterpret_cast<const ANSICHAR*>(Buffer + HeaderStart), static_cast<int32>(HeaderLen));
		const FString HeaderStr(HeaderConv.Length(), HeaderConv.Get());

		// Parse 'descr': '...' or "..."
		auto ExtractStringField = [&HeaderStr](const FString& Key, FString& OutValue) -> bool
		{
			int32 KeyPos = HeaderStr.Find(FString::Printf(TEXT("'%s'"), *Key));
			if (KeyPos == INDEX_NONE)
			{
				KeyPos = HeaderStr.Find(FString::Printf(TEXT("\"%s\""), *Key));
			}
			if (KeyPos == INDEX_NONE) return false;
			const int32 ColonPos = HeaderStr.Find(TEXT(":"), ESearchCase::CaseSensitive, ESearchDir::FromStart, KeyPos);
			if (ColonPos == INDEX_NONE) return false;
			int32 QuoteStart = INDEX_NONE;
			TCHAR QuoteChar = 0;
			for (int32 i = ColonPos + 1; i < HeaderStr.Len(); ++i)
			{
				if (HeaderStr[i] == TEXT('\'') || HeaderStr[i] == TEXT('"'))
				{
					QuoteStart = i;
					QuoteChar = HeaderStr[i];
					break;
				}
			}
			if (QuoteStart == INDEX_NONE) return false;
			const int32 QuoteEnd = HeaderStr.Find(FString::Chr(QuoteChar), ESearchCase::CaseSensitive, ESearchDir::FromStart, QuoteStart + 1);
			if (QuoteEnd == INDEX_NONE) return false;
			OutValue = HeaderStr.Mid(QuoteStart + 1, QuoteEnd - QuoteStart - 1);
			return true;
		};

		if (!ExtractStringField(TEXT("descr"), OutArray.Descr))
		{
			OutError = FString::Printf(TEXT("NPY header missing 'descr': %s"), *HeaderStr);
			return false;
		}

		// Verify fortran_order is False
		if (HeaderStr.Contains(TEXT("'fortran_order': True")) || HeaderStr.Contains(TEXT("\"fortran_order\": True")))
		{
			OutError = TEXT("Fortran-order NPY arrays are not supported");
			return false;
		}

		// Parse 'shape': (...)
		int32 ShapeKey = HeaderStr.Find(TEXT("'shape'"));
		if (ShapeKey == INDEX_NONE) ShapeKey = HeaderStr.Find(TEXT("\"shape\""));
		if (ShapeKey == INDEX_NONE)
		{
			OutError = TEXT("NPY header missing 'shape'");
			return false;
		}
		const int32 OpenParen = HeaderStr.Find(TEXT("("), ESearchCase::CaseSensitive, ESearchDir::FromStart, ShapeKey);
		const int32 CloseParen = (OpenParen != INDEX_NONE)
			? HeaderStr.Find(TEXT(")"), ESearchCase::CaseSensitive, ESearchDir::FromStart, OpenParen + 1)
			: INDEX_NONE;
		if (OpenParen == INDEX_NONE || CloseParen == INDEX_NONE)
		{
			OutError = TEXT("Malformed NPY shape tuple");
			return false;
		}
		const FString ShapeBody = HeaderStr.Mid(OpenParen + 1, CloseParen - OpenParen - 1).TrimStartAndEnd();
		if (!ShapeBody.IsEmpty())
		{
			TArray<FString> Parts;
			ShapeBody.ParseIntoArray(Parts, TEXT(","), true);
			for (FString Part : Parts)
			{
				Part.TrimStartAndEndInline();
				if (Part.IsEmpty()) continue;
				const int64 Dim = FCString::Atoi64(*Part);
				if (Dim < 0)
				{
					OutError = TEXT("Negative dimension in NPY shape");
					return false;
				}
				OutArray.Shape.Add(Dim);
			}
		}

		const int32 ElemSize = OutArray.ElementSize();
		if (ElemSize <= 0)
		{
			OutError = FString::Printf(TEXT("Unsupported NPY dtype '%s'"), *OutArray.Descr);
			return false;
		}

		const int64 DataOffset = HeaderStart + HeaderLen;
		const int64 ExpectedBytes = OutArray.NumElements() * static_cast<int64>(ElemSize);
		if (DataOffset + ExpectedBytes != Size)
		{
			OutError = FString::Printf(TEXT("NPY payload size mismatch: got %lld, expected %lld"), Size - DataOffset, ExpectedBytes);
			return false;
		}

		OutArray.Data.SetNumUninitialized(static_cast<int32>(ExpectedBytes));
		if (ExpectedBytes > 0)
		{
			FMemory::Memcpy(OutArray.Data.GetData(), Buffer + DataOffset, static_cast<size_t>(ExpectedBytes));
		}
		return true;
	}

	bool LoadNpzFile(const FString& FilePath, TMap<FString, FAdaShareGSNpyArray>& OutArrays, FString& OutError)
	{
		OutArrays.Reset();
		TArray<uint8> FileBytes;
		if (!FFileHelper::LoadFileToArray(FileBytes, *FilePath))
		{
			OutError = FString::Printf(TEXT("Failed to read NPZ file: %s"), *FilePath);
			return false;
		}
		const uint8* Base = FileBytes.GetData();
		const int64 FileSize = FileBytes.Num();
		if (FileSize < 22)
		{
			OutError = TEXT("NPZ file too small to be a valid ZIP archive");
			return false;
		}

		// Locate End of Central Directory (0x06054B50)
		int64 EocdPos = -1;
		const int64 MinEocdPos = FMath::Max<int64>(0, FileSize - 65557);
		for (int64 P = FileSize - 22; P >= MinEocdPos; --P)
		{
			if (ReadU32LE(Base + P) == 0x06054B50u)
			{
				const uint16 CommentLen = ReadU16LE(Base + P + 20);
				if (P + 22 + CommentLen == FileSize)
				{
					EocdPos = P;
					break;
				}
			}
		}
		if (EocdPos < 0)
		{
			OutError = TEXT("Could not locate ZIP End-of-Central-Directory");
			return false;
		}

		uint64 TotalEntries = ReadU16LE(Base + EocdPos + 10);
		uint64 CentralDirSize = ReadU32LE(Base + EocdPos + 12);
		uint64 CentralDirOffset = ReadU32LE(Base + EocdPos + 16);

		// Support ZIP64 EOCD if present
		if (EocdPos >= 20 && ReadU32LE(Base + EocdPos - 20) == 0x07064B50u)
		{
			const uint64 Zip64EocdOffset = ReadU64LE(Base + EocdPos - 20 + 8);
			if (Zip64EocdOffset + 56 <= static_cast<uint64>(FileSize) &&
				ReadU32LE(Base + Zip64EocdOffset) == 0x06064B50u)
			{
				TotalEntries = ReadU64LE(Base + Zip64EocdOffset + 32);
				CentralDirSize = ReadU64LE(Base + Zip64EocdOffset + 40);
				CentralDirOffset = ReadU64LE(Base + Zip64EocdOffset + 48);
			}
		}

		if (CentralDirOffset + CentralDirSize > static_cast<uint64>(FileSize))
		{
			OutError = TEXT("ZIP Central Directory extends past EOF");
			return false;
		}

		TArray<FZipEntryInfo> Entries;
		Entries.Reserve(static_cast<int32>(FMath::Min<uint64>(TotalEntries, 1024)));

		uint64 Pos = CentralDirOffset;
		for (uint64 Idx = 0; Idx < TotalEntries; ++Idx)
		{
			if (Pos + 46 > CentralDirOffset + CentralDirSize || ReadU32LE(Base + Pos) != 0x02014B50u)
			{
				OutError = TEXT("Corrupt ZIP Central Directory entry");
				return false;
			}
			FZipEntryInfo Info;
			Info.Method = ReadU16LE(Base + Pos + 10);
			Info.ExpectedCRC = ReadU32LE(Base + Pos + 16);
			Info.CompSize = ReadU32LE(Base + Pos + 20);
			Info.UncompSize = ReadU32LE(Base + Pos + 24);
			const uint16 NameLen = ReadU16LE(Base + Pos + 28);
			const uint16 ExtraLen = ReadU16LE(Base + Pos + 30);
			const uint16 CommentLen = ReadU16LE(Base + Pos + 32);
			Info.LocalHeaderOffset = ReadU32LE(Base + Pos + 42);

			if (Pos + 46 + NameLen + ExtraLen + CommentLen > CentralDirOffset + CentralDirSize)
			{
				OutError = TEXT("Truncated ZIP Central Directory entry");
				return false;
			}

			const FUTF8ToTCHAR NameConv(reinterpret_cast<const ANSICHAR*>(Base + Pos + 46), static_cast<int32>(NameLen));
			Info.Name = FString(NameConv.Length(), NameConv.Get());

			// Parse ZIP64 extra field (Header ID 0x0001) when 32-bit fields are 0xFFFFFFFF
			const uint8* ExtraPtr = Base + Pos + 46 + NameLen;
			uint16 ExtraPos = 0;
			while (ExtraPos + 4 <= ExtraLen)
			{
				const uint16 HeaderId = ReadU16LE(ExtraPtr + ExtraPos);
				const uint16 DataSize = ReadU16LE(ExtraPtr + ExtraPos + 2);
				ExtraPos += 4;
				if (ExtraPos + DataSize > ExtraLen) break;
				if (HeaderId == 0x0001u)
				{
					uint16 FieldOff = 0;
					if (Info.UncompSize == 0xFFFFFFFFu && FieldOff + 8 <= DataSize)
					{
						Info.UncompSize = ReadU64LE(ExtraPtr + ExtraPos + FieldOff);
						FieldOff += 8;
					}
					if (Info.CompSize == 0xFFFFFFFFu && FieldOff + 8 <= DataSize)
					{
						Info.CompSize = ReadU64LE(ExtraPtr + ExtraPos + FieldOff);
						FieldOff += 8;
					}
					if (Info.LocalHeaderOffset == 0xFFFFFFFFu && FieldOff + 8 <= DataSize)
					{
						Info.LocalHeaderOffset = ReadU64LE(ExtraPtr + ExtraPos + FieldOff);
						FieldOff += 8;
					}
				}
				ExtraPos += DataSize;
			}

			Entries.Add(MoveTemp(Info));
			Pos += 46 + NameLen + ExtraLen + CommentLen;
		}

		// Decompress and parse all .npy entries in parallel
		TArray<FAdaShareGSNpyArray> DecodedArrays;
		TArray<FString> EntryErrors;
		DecodedArrays.SetNum(Entries.Num());
		EntryErrors.SetNum(Entries.Num());

		ParallelFor(Entries.Num(), [&](int32 Index)
		{
			const FZipEntryInfo& Entry = Entries[Index];
			if (!Entry.Name.EndsWith(TEXT(".npy")))
			{
				return;
			}
			if (Entry.LocalHeaderOffset + 30 > static_cast<uint64>(FileSize) ||
				ReadU32LE(Base + Entry.LocalHeaderOffset) != 0x04034B50u)
			{
				EntryErrors[Index] = FString::Printf(TEXT("Invalid local ZIP header for %s"), *Entry.Name);
				return;
			}
			const uint16 LocalNameLen = ReadU16LE(Base + Entry.LocalHeaderOffset + 26);
			const uint16 LocalExtraLen = ReadU16LE(Base + Entry.LocalHeaderOffset + 28);
			const uint64 PayloadOffset = Entry.LocalHeaderOffset + 30 + LocalNameLen + LocalExtraLen;
			if (PayloadOffset + Entry.CompSize > static_cast<uint64>(FileSize))
			{
				EntryErrors[Index] = FString::Printf(TEXT("Truncated ZIP payload for %s"), *Entry.Name);
				return;
			}

			TArray<uint8> Uncompressed;
			FString LocalError;
			bool bOk = false;
			if (Entry.Method == 0)
			{
				Uncompressed.SetNumUninitialized(static_cast<int32>(Entry.UncompSize));
				if (Entry.UncompSize > 0)
				{
					FMemory::Memcpy(Uncompressed.GetData(), Base + PayloadOffset, static_cast<size_t>(Entry.UncompSize));
				}
				bOk = (Entry.CompSize == Entry.UncompSize);
			}
			else if (Entry.Method == 8)
			{
				bOk = AdaShareGSCompression::DecompressDeflateRaw(
					Base + PayloadOffset, static_cast<int64>(Entry.CompSize),
					static_cast<int64>(Entry.UncompSize), Uncompressed, LocalError);
			}
			else if (Entry.Method == 14)
			{
				bOk = AdaShareGSCompression::DecompressZipLzma1(
					Base + PayloadOffset, static_cast<int64>(Entry.CompSize),
					static_cast<int64>(Entry.UncompSize), Uncompressed, LocalError);
			}
			else
			{
				LocalError = FString::Printf(TEXT("Unsupported ZIP compression method %u"), Entry.Method);
			}

			if (!bOk)
			{
				EntryErrors[Index] = FString::Printf(TEXT("%s: %s"), *Entry.Name, *LocalError);
				return;
			}
			if (AdaShareGSCompression::ComputeCRC32(Uncompressed.GetData(), Uncompressed.Num()) != Entry.ExpectedCRC)
			{
				EntryErrors[Index] = FString::Printf(TEXT("%s: ZIP CRC32 mismatch"), *Entry.Name);
				return;
			}
			if (!ParseNpyBuffer(Uncompressed.GetData(), Uncompressed.Num(), DecodedArrays[Index], LocalError))
			{
				EntryErrors[Index] = FString::Printf(TEXT("%s: %s"), *Entry.Name, *LocalError);
			}
		});

		for (int32 i = 0; i < Entries.Num(); ++i)
		{
			if (!EntryErrors[i].IsEmpty())
			{
				OutError = EntryErrors[i];
				return false;
			}
			if (Entries[i].Name.EndsWith(TEXT(".npy")))
			{
				FString Key = Entries[i].Name.LeftChop(4);
				OutArrays.Add(MoveTemp(Key), MoveTemp(DecodedArrays[i]));
			}
		}
		return true;
	}
}
