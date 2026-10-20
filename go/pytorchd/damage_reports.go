package pytorchd

import (
	"context"
	"fmt"
	"io"

	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	"github.com/openabstractions/abstraction-identity/listen"
	"github.com/openabstractions/abstraction-provider-kit/go/providerhost"
	content "github.com/openabstractions/abstraction-storage/go/abstraction/storage/content"
	"github.com/openabstractions/abstraction-storage/go/modelfiles"
)

// damageReports reports each model file whose bytes did not match its pin
// to the runtime's inventory@1, whose owner hashes it again. A runtime of
// an earlier version gets a log line, and the proof at the next load
// refuses the file again.
func damageReports(ctx context.Context, getenv func(string) string, stderr io.Writer) func(path, digest string) {
	inventory := func() (*content.InventoryClient, error) {
		endpoint := getenv("ABSTRACTION_CONTENT_ENDPOINT")
		if endpoint == "" {
			var err error
			if endpoint, err = bootstrap.InstalledEndpoint("storage-content-v1"); err != nil {
				return nil, err
			}
		}
		return content.NewInventoryClient(listen.FrameClient{Endpoint: endpoint, Server: providerhost.RuntimeServer(getenv)}), nil
	}
	return modelfiles.DamageReports(ctx, inventory, nil, func(format string, a ...any) {
		//unchecked: a log line on stderr
		fmt.Fprintf(stderr, "pytorchd: "+format+"\n", a...)
	})
}
