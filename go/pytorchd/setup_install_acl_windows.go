package pytorchd

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"unsafe"

	"github.com/openabstractions/abstraction-identity/fileid"
	"golang.org/x/sys/windows"
)

// Unlike a read-only folder check, installation must keep foreign principals
// from adding entries here or inheriting a right to change the new children.
const setupInstallChange = windows.FILE_WRITE_DATA | windows.FILE_APPEND_DATA |
	windows.FILE_WRITE_EA | windows.FILE_WRITE_ATTRIBUTES | 0x40 /* FILE_DELETE_CHILD */ |
	windows.DELETE | windows.WRITE_DAC | windows.WRITE_OWNER | windows.GENERIC_ALL | windows.GENERIC_WRITE

func checkSetupInstallEntry(ctx context.Context, path, account string, administrators []string, directory bool) (fileid.FileID, error) {
	entry, err := fileid.Open(ctx, fileid.Self, path, fileid.Options{Read: true, Links: fileid.RefuseLinks})
	if err != nil {
		return fileid.FileID{}, err
	}
	defer entry.Close()
	id := entry.FileID()
	if id.IsDir() != directory {
		return fileid.FileID{}, fmt.Errorf("unexpected kind of installation entry: %s", path)
	}
	if !directory {
		info, err := entry.File().Stat()
		if err != nil {
			return fileid.FileID{}, err
		}
		if !info.Mode().IsRegular() || id.Links() != 1 {
			return fileid.FileID{}, fmt.Errorf("an ordinary single-name file is required: %s", path)
		}
	}
	sd, err := windows.GetSecurityInfo(windows.Handle(entry.File().Fd()), windows.SE_FILE_OBJECT,
		windows.OWNER_SECURITY_INFORMATION|windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		return fileid.FileID{}, err
	}
	owner, _, err := sd.Owner()
	if err != nil || owner == nil || owner.String() != account {
		return fileid.FileID{}, fmt.Errorf("installation entry must belong to this account: %s", path)
	}
	list, _, err := sd.DACL()
	if err != nil {
		return fileid.FileID{}, err
	}
	if list == nil {
		return fileid.FileID{}, errors.New("installation entry has no access list")
	}
	for i := uint32(0); i < uint32(list.AceCount); i++ {
		var ace *windows.ACCESS_ALLOWED_ACE
		if err := windows.GetAce(list, i, &ace); err != nil {
			return fileid.FileID{}, err
		}
		switch ace.Header.AceType {
		case windows.ACCESS_DENIED_ACE_TYPE:
			continue
		case windows.ACCESS_ALLOWED_ACE_TYPE:
		default:
			return fileid.FileID{}, errors.New("installation entry has an unsupported access entry")
		}
		if ace.Mask&setupInstallChange == 0 {
			continue
		}
		sid := (*windows.SID)(unsafe.Pointer(&ace.SidStart)).String()
		if sid != account && !slices.Contains(administrators, sid) {
			return fileid.FileID{}, fmt.Errorf("another principal can change this installation path or its children: %s", path)
		}
	}
	return id, nil
}
