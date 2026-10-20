package pytorchd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSetupRemoveUnavailableKeepsComponentFiles(t *testing.T) {
	skipElevatedInstall(t)
	root := t.TempDir()
	added := filepath.Join(root, "personal.txt")
	if err := os.WriteFile(added, []byte("personal contents"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"remove"}, {"remove", "--root", root, "--expected-root-key", "fixture-key"}} {
		var out, failure bytes.Buffer
		if code := runSetup(t.Context(), args, &out, &failure); code != 1 || out.Len() != 0 ||
			strings.TrimSpace(failure.String()) != "PyTorch can't be removed in this version. Nothing was changed." {
			t.Fatalf("setup remove returned %d, stdout %q, stderr %q", code, &out, &failure)
		}
	}
	got, err := os.ReadFile(added)
	if err != nil || string(got) != "personal contents" {
		t.Fatalf("file changed while removal was off: %q, %v", got, err)
	}

	for _, args := range [][]string{{"inputs", "--expected-root-key="}, {"inputs", "--expected-root-key", "key"}, {"install", "--root", root, "--expected-root-key="}} {
		var out, failure bytes.Buffer
		if code := runSetup(t.Context(), args, &out, &failure); code != 2 {
			t.Fatalf("managed removal flag was accepted in another command: %d, %s", code, &failure)
		}
	}
}
