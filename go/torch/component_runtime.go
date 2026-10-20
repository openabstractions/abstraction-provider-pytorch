package torch

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// packagedSupplement is the engine package's copy of the runtime file,
// beside pytorchd in folder, which must be the pin.
func packagedSupplement(folder string, pin programfiles.File) (string, error) {
	if folder == "" {
		exe, err := os.Executable()
		if err != nil {
			return "", err
		}
		folder = filepath.Dir(exe)
	}
	p := filepath.Join(folder, path.Base(pin.Path))
	if err := verifyFile(p, pin); err != nil {
		return "", fmt.Errorf("the engine package's C++ runtime file: %w", err)
	}
	return p, nil
}

// installSupplement places the C++ runtime file beside torch's DLLs from
// the engine package's folder when it is missing, and says what it did. A file that is
// there with the pinned bytes stays. One with other bytes is renamed aside
// and the pinned copy placed: OpenAbstractions repairs its own folder. The
// caller holds the install lock. A package folder without the pinned file
// stops the install, since the package declares it.
func (o ComponentInstall) installSupplement() (string, error) {
	pin := o.runtime.Supplement
	if pin.Path == "" {
		return "", nil
	}
	dst := filepath.Join(o.sitePackages(), filepath.FromSlash(pin.Path))
	err := verifyFile(dst, pin)
	if err == nil {
		return "", nil
	}
	src, srcErr := packagedSupplement(o.programDir, pin)
	if srcErr != nil {
		return "", fmt.Errorf("the package declares %s and its folder lacks it: %w", pin.Path, srcErr)
	}
	said := "placed the C++ runtime file " + dst
	if !errors.Is(err, os.ErrNotExist) {
		aside, err := renameAside(dst)
		if err != nil {
			return "", fmt.Errorf("%s holds other bytes than the reviewed C++ runtime file and could not be moved aside: %w", dst, err)
		}
		said = "moved a C++ runtime file of other bytes to " + aside + " and " + said
	}
	if err := writeSupplement(src, dst, pin); err != nil {
		return "", err
	}
	return said, nil
}

// renameAside moves p to the first free name of p.aside, p.aside-2, ...
// and returns that name.
func renameAside(p string) (string, error) {
	for i := 1; i < 1000; i++ {
		name := p + ".aside"
		if i > 1 {
			name = fmt.Sprintf("%s.aside-%d", p, i)
		}
		if _, err := os.Lstat(name); !errors.Is(err, os.ErrNotExist) {
			continue
		}
		return name, os.Rename(p, name)
	}
	return "", errors.New("no free name to move it aside")
}

// writeSupplement copies src to a new dst and checks the copy against pin;
// a copy that is not the pin is removed.
func writeSupplement(src, dst string, pin programfiles.File) (err error) {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			// The partial copy is this install's own new file.
			_ = os.Remove(dst)
		}
	}()
	_, err = io.Copy(out, io.LimitReader(in, pin.Size+1))
	if err = errors.Join(err, out.Sync(), out.Close()); err != nil {
		return err
	}
	return verifyFile(dst, pin)
}
