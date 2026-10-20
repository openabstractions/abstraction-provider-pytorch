package torch

import (
	"testing"

	"github.com/openabstractions/abstraction-identity/listen"
)

// A published picture is as large as the caller's share, the bound the
// runtime asks it to fit; no other output is published here.
func TestImageOutputLimitIsTheCallersShare(t *testing.T) {
	share := listen.NewRequestTable().CallerShareBytes()
	for _, c := range []struct {
		profile, media string
		limit          int64
		ok             bool
	}{
		{"image", "image/*", share, true},
		{"image", "image/png", 0, false},
		{"speech", "audio/wav", 0, false},
		{"video", "video/webm", 0, false},
	} {
		limit, ok := ImageOutputLimit(c.profile, c.media)
		if limit != c.limit || ok != c.ok {
			t.Errorf("ImageOutputLimit(%q, %q) = %d %v, want %d %v", c.profile, c.media, limit, ok, c.limit, c.ok)
		}
	}
}
