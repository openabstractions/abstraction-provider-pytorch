package pytorchd

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/fileid"
	"github.com/openabstractions/abstraction-identity/go/trustedpath"
	"github.com/openabstractions/abstraction-provider-pytorch/go/internal/pythonbase"
	"github.com/openabstractions/abstraction-provider-pytorch/go/torch"
	"github.com/openabstractions/abstraction-storage/go/layout"
)

var (
	setupInstallRefuseElevated = programfiles.RefuseElevated
	setupInstallAccountData    = layout.LocalAppData
	installSetupComponent      = torch.InstallComponent
)

type setupInstallFolder struct {
	label, path string
	mayCreate   bool
}

// admitSetupInstallFolders keeps the existing input and output directory
// names in the running account's OA trees for the duration of installation.
// The known folder comes from the process token; the CLI and environment
// never select the authority root.
func admitSetupInstallFolders(ctx context.Context, options torch.ComponentInstall) (release func(), err error) {
	local, err := setupInstallAccountData()
	if err != nil {
		return nil, err
	}
	localID, err := fileid.Resolve(ctx, fileid.Self, local, fileid.Options{Links: fileid.RefuseLinks})
	if err != nil || !localID.IsDir() {
		return nil, errors.New("this account's local application data must be an existing ordinary folder")
	}
	account, err := programfiles.AccountSID()
	if err != nil {
		return nil, err
	}
	folders := []setupInstallFolder{
		{label: "component root", path: options.Root},
		{label: "Python input", path: options.PythonHome},
		{label: "provider state", path: options.State, mayCreate: true},
	}
	for _, path := range options.Wheels {
		folders = append(folders, setupInstallFolder{label: "wheel input", path: path})
	}
	if options.Source != "" {
		folders = append(folders, setupInstallFolder{label: "source input", path: options.Source})
	}
	var held []*programfiles.Hold
	closeAll := func() {
		for i := len(held) - 1; i >= 0; i-- {
			// The handles carry only directory names and metadata.
			_ = held[i].Release()
		}
	}
	defer func() {
		if err != nil {
			closeAll()
		}
	}()
	for _, folder := range folders {
		h, err := holdSetupInstallFolder(ctx, localID, account, folder)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", folder.label, err)
		}
		held = append(held, h)
	}
	if err := checkSetupInstallChildren(ctx, options, account); err != nil {
		return nil, err
	}
	return closeAll, nil
}

func holdSetupInstallFolder(ctx context.Context, local fileid.FileID, account string, folder setupInstallFolder) (*programfiles.Hold, error) {
	if !filepath.IsAbs(folder.path) {
		return nil, errors.New("an absolute local folder is required")
	}
	if err := fileid.OlderPath(folder.path); err != nil {
		return nil, err
	}
	// Only provider state can start absent. The component and all selected
	// inputs must already be present before the owner can make a change.
	existing := filepath.Clean(folder.path)
	var h fileid.Handle
	for {
		var err error
		h, err = fileid.Open(ctx, fileid.Self, existing, fileid.Options{Links: fileid.RefuseLinks})
		if err == nil {
			break
		}
		if !folder.mayCreate || !errors.Is(err, fs.ErrNotExist) || filepath.Dir(existing) == existing {
			return nil, err
		}
		if err := fileid.SafeName(filepath.Base(existing)); err != nil {
			return nil, err
		}
		existing = filepath.Dir(existing)
	}
	defer h.Close()
	if !h.FileID().IsDir() {
		return nil, errors.New("an ordinary folder is required")
	}
	held, err := programfiles.HoldDirectory(existing)
	if err != nil {
		return nil, err
	}
	if err := checkSetupInstallOwner(ctx, h, local, account, existing != filepath.Clean(folder.path)); err != nil {
		_ = held.Release()
		return nil, err
	}
	return held, nil
}

func checkSetupInstallOwner(ctx context.Context, folder fileid.Handle, local fileid.FileID, account string, creating bool) error {
	current, err := fileid.Resolve(ctx, fileid.Self, local.Path(), fileid.Options{Links: fileid.RefuseLinks})
	if err != nil || !current.Equal(local) {
		return errors.New("this account's local application data changed during admission")
	}
	var boundary fileid.FileID
	for _, area := range []string{"OA", "OpenAbstractions"} {
		h, err := fileid.Open(ctx, fileid.Self, filepath.Join(local.Path(), area), fileid.Options{Links: fileid.RefuseLinks})
		if err != nil {
			continue
		}
		relation, err := folder.Relate(h)
		if h.FileID().IsDir() && err == nil &&
			(relation.Kind == fileid.RelationInside || creating && relation.Kind == fileid.RelationSame) {
			boundary = h.FileID()
		}
		h.Close()
		if !boundary.IsZero() {
			break
		}
	}
	if boundary.IsZero() {
		return errors.New("folder is outside this account's OA roots")
	}
	owners := trustedpath.MachineOwners()
	owners.Account = true
	for path := folder.FileID().Path(); ; path = filepath.Dir(path) {
		if err := trustedpath.CheckFolderWithin(path, owners); err != nil {
			return err
		}
		id, err := checkSetupInstallEntry(ctx, path, account, owners.SIDs, true)
		if err != nil {
			return err
		}
		if id.Equal(boundary) {
			return nil
		}
		if filepath.Dir(path) == path {
			return errors.New("the account's OA root changed during admission")
		}
	}
}

// Check the names the component installer can consume or replace. A safe
// parent does not attest the access entries of children already placed there.
func checkSetupInstallChildren(ctx context.Context, options torch.ComponentInstall, account string) error {
	administrators := trustedpath.MachineOwners().SIDs
	checkTree := func(root string, optional bool, keep func(string, bool) bool) error {
		return filepath.WalkDir(root, func(path string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				if optional && path == root && errors.Is(walkErr, fs.ErrNotExist) {
					return nil
				}
				return walkErr
			}
			if keep != nil && path != root {
				relative, err := filepath.Rel(root, path)
				if err != nil {
					return err
				}
				if !keep(filepath.ToSlash(relative), entry.IsDir()) {
					if entry.IsDir() {
						return filepath.SkipDir
					}
					return nil
				}
			}
			_, err := checkSetupInstallEntry(ctx, path, account, administrators, path == root || entry.IsDir())
			return err
		})
	}
	if err := checkTree(options.PythonHome, false, pythonbase.Keep); err != nil {
		return fmt.Errorf("Python input: %w", err)
	}
	// The production wheel scan reads every regular .whl it finds.
	keepWheel := func(name string, directory bool) bool { return directory || filepath.Ext(name) == ".whl" }
	for _, root := range options.Wheels {
		if err := checkTree(root, false, keepWheel); err != nil {
			return fmt.Errorf("wheel input: %w", err)
		}
	}
	// The sandbox owns its cache, temp and work folders, whose explicit
	// AppContainer Modify grants are part of the installed configuration.
	for _, root := range []string{options.EngineDir(), filepath.Join(options.State, "engine")} {
		if err := checkTree(root, true, nil); err != nil {
			return fmt.Errorf("existing installation: %w", err)
		}
	}
	manifest := options.Manifest()
	// The Kit's sandbox lockPath opens this sibling before editing the manifest.
	for _, path := range []string{manifest, manifest + ".lock"} {
		_, err := checkSetupInstallEntry(ctx, path, account, administrators, false)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("sandbox control: %w", err)
		}
	}
	return nil
}
