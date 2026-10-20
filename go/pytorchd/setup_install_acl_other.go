//go:build !windows

package pytorchd

import (
	"context"
	"errors"

	"github.com/openabstractions/abstraction-identity/fileid"
)

func checkSetupInstallEntry(context.Context, string, string, []string, bool) (fileid.FileID, error) {
	return fileid.FileID{}, errors.New("this platform has no reviewed PyTorch setup")
}
