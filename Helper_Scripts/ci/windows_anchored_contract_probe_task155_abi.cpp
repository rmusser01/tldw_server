// Task155: syntax-only checks against actual verified Microsoft package headers.
// Two generated translation units select public and WDK declarations separately.
// There is no executable, handwritten SDK declaration, library or runtime probe.
#include <cstddef>
#include <type_traits>

#if !defined(TASK155_PUBLIC) || !defined(TASK155_EXPECT_NAME_OFFSET)
#error Task155 requires its frozen wrapper and expected-offset switch
#endif

#if TASK155_PUBLIC == 1
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#include <winternl.h>
#include <aclapi.h>
#include <sddl.h>

static_assert(sizeof(BOOL) == 4 && sizeof(DWORD) == 4);
static_assert(sizeof(SECURITY_ATTRIBUTES) == 24);
static_assert(offsetof(SECURITY_ATTRIBUTES, nLength) == 0);
static_assert(offsetof(SECURITY_ATTRIBUTES, lpSecurityDescriptor) == 8);
static_assert(offsetof(SECURITY_ATTRIBUTES, bInheritHandle) == 16);
static_assert(sizeof(SID_AND_ATTRIBUTES) == 16);
static_assert(offsetof(SID_AND_ATTRIBUTES, Attributes) == 8);
static_assert(sizeof(TOKEN_USER) == 16 && sizeof(TOKEN_MANDATORY_LABEL) == 16);
static_assert(offsetof(TOKEN_GROUPS, Groups) == 8);
static_assert(sizeof(LUID) == 8 && sizeof(LUID_AND_ATTRIBUTES) == 12);
static_assert(offsetof(LUID_AND_ATTRIBUTES, Attributes) == 8);
static_assert(offsetof(TOKEN_PRIVILEGES, Privileges) == 4);
static_assert(offsetof(SID, SubAuthority) == 8 && SID_MAX_SUB_AUTHORITIES == 15);
static_assert(sizeof(ACL_SIZE_INFORMATION) == 12);
static_assert(sizeof(ACE_HEADER) == 4 && offsetof(ACCESS_ALLOWED_ACE, SidStart) == 8);
static_assert(sizeof(FILE_ID_INFO) == 24 && offsetof(FILE_ID_INFO, FileId) == 8);
static_assert(sizeof(FILE_ATTRIBUTE_TAG_INFO) == 8);
static_assert(TokenUser == 1 && TokenGroups == 2 && TokenPrivileges == 3);
static_assert(TokenElevationType == 18 && TokenElevation == 20 && TokenIntegrityLevel == 25);
static_assert(TokenElevationTypeDefault == 1 && TokenElevationTypeFull == 2 && TokenElevationTypeLimited == 3);
static_assert(TOKEN_QUERY == 8 && ERROR_NO_TOKEN == 1008);
static_assert(FILE_FLAG_BACKUP_SEMANTICS == 0x02000000 && FILE_FLAG_OPEN_REPARSE_POINT == 0x00200000);
static_assert(FILE_ALL_ACCESS == 0x001f01ff && READ_CONTROL == 0x00020000);
static_assert(SE_DACL_PROTECTED == 0x1000 && SE_GROUP_USE_FOR_DENY_ONLY == 0x10);
static_assert(SE_SELF_RELATIVE == 0x8000 && SE_FILE_OBJECT == 1);
static_assert(OWNER_SECURITY_INFORMATION == 1 && DACL_SECURITY_INFORMATION == 4);
static_assert(FileAttributeTagInfo == 9 && FileIdInfo == 18 && FILE_TYPE_DISK == 1);
static_assert(DRIVE_FIXED == 3 && FILE_PERSISTENT_ACLS == 8 && FILE_SUPPORTS_HARD_LINKS == 0x00400000);
static_assert(ERROR_IO_INCOMPLETE == 996 && ERROR_IO_PENDING == 997);
using CreateDirectorySignature = BOOL(WINAPI *)(LPCWSTR, LPSECURITY_ATTRIBUTES);
using CreateFileSignature = HANDLE(WINAPI *)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
using TokenQuerySignature = BOOL(WINAPI *)(HANDLE, TOKEN_INFORMATION_CLASS, LPVOID, DWORD, PDWORD);
using DescriptorSignature = BOOL(WINAPI *)(LPCWSTR, DWORD, PSECURITY_DESCRIPTOR *, PULONG);
using SecurityInfoSignature = DWORD(WINAPI *)(HANDLE, SE_OBJECT_TYPE, SECURITY_INFORMATION,
    PSID *, PSID *, PACL *, PACL *, PSECURITY_DESCRIPTOR *);
using VolumeSignature = BOOL(WINAPI *)(HANDLE, LPWSTR, DWORD, LPDWORD, LPDWORD, LPDWORD, LPWSTR, DWORD);
static_assert(std::is_same_v<decltype(&CreateDirectoryW), CreateDirectorySignature>);
static_assert(std::is_same_v<decltype(&CreateFileW), CreateFileSignature>);
static_assert(std::is_same_v<decltype(&GetTokenInformation), TokenQuerySignature>);
static_assert(std::is_same_v<decltype(&ConvertStringSecurityDescriptorToSecurityDescriptorW), DescriptorSignature>);
static_assert(std::is_same_v<decltype(&GetSecurityInfo), SecurityInfoSignature>);
static_assert(std::is_same_v<decltype(&GetVolumeInformationByHandleW), VolumeSignature>);
using NativeCreateSignature = NTSTATUS(NTAPI *)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES,
    PIO_STATUS_BLOCK, PLARGE_INTEGER, ULONG, ULONG, ULONG, ULONG, PVOID, ULONG);
static_assert(std::is_same_v<decltype(&NtCreateFile), NativeCreateSignature>);

#elif TASK155_PUBLIC == 0
// Deliberately no Windows.h/winternl.h mixing in this translation unit.
#include <ntifs.h>
static_assert(FileLinkInformation == 11 && FileLinkInformationEx == 72);
static_assert(FileDispositionInformation == 13);
static_assert(sizeof(FILE_LINK_INFORMATION) == 24);
static_assert(offsetof(FILE_LINK_INFORMATION, ReplaceIfExists) == 0);
static_assert(sizeof(((FILE_LINK_INFORMATION *)nullptr)->ReplaceIfExists) == 1);
static_assert(offsetof(FILE_LINK_INFORMATION, RootDirectory) == 8);
static_assert(offsetof(FILE_LINK_INFORMATION, FileNameLength) == 16);
static_assert(offsetof(FILE_LINK_INFORMATION, FileName) == TASK155_EXPECT_NAME_OFFSET,
              "TASK155_LINK_NAME_OFFSET");
static_assert(sizeof(FILE_DISPOSITION_INFORMATION) == 1);
static_assert(offsetof(FILE_DISPOSITION_INFORMATION, DeleteFile) == 0);
using SetInformationSignature = NTSTATUS(NTAPI *)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, FILE_INFORMATION_CLASS);
static_assert(std::is_same_v<decltype(&ZwSetInformationFile), SetInformationSignature>);
// User-mode uses NtSetInformationFile, as the Microsoft API reference specifies;
// Zw's actual WDK declaration checks the published parameter ABI, not permissions.
#else
#error Invalid Task155 translation-unit selector
#endif

static_assert(sizeof(void *) == 8 && sizeof(HANDLE) == 8 && sizeof(WCHAR) == 2);
static_assert(sizeof(BOOLEAN) == 1 && sizeof(ULONG) == 4 && sizeof(NTSTATUS) == 4);
static_assert(sizeof(UNICODE_STRING) == 16 && offsetof(UNICODE_STRING, Buffer) == 8);
static_assert(sizeof(OBJECT_ATTRIBUTES) == 48);
static_assert(offsetof(OBJECT_ATTRIBUTES, RootDirectory) == 8);
static_assert(offsetof(OBJECT_ATTRIBUTES, ObjectName) == 16);
static_assert(offsetof(OBJECT_ATTRIBUTES, Attributes) == 24);
static_assert(offsetof(OBJECT_ATTRIBUTES, SecurityDescriptor) == 32);
static_assert(sizeof(IO_STATUS_BLOCK) == 16 && offsetof(IO_STATUS_BLOCK, Information) == 8);
static_assert(FILE_OPEN == 1 && FILE_CREATE == 2 && FILE_CREATED == 2 && FILE_OPENED == 1);
static_assert(FILE_DIRECTORY_FILE == 1 && FILE_SYNCHRONOUS_IO_NONALERT == 0x20);
static_assert(FILE_NON_DIRECTORY_FILE == 0x40);
static_assert((DELETE | READ_CONTROL | SYNCHRONIZE | FILE_LIST_DIRECTORY | FILE_ADD_FILE |
    FILE_ADD_SUBDIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES) == 0x001300a7);
static_assert((DELETE | READ_CONTROL | SYNCHRONIZE | FILE_READ_DATA | FILE_WRITE_DATA |
    FILE_READ_ATTRIBUTES) == 0x00130083);
static_assert(FILE_OPEN_REPARSE_POINT == 0x00200000 && OBJ_CASE_INSENSITIVE == 0x40);
