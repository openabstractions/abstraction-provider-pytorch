package torch

import (
	"context"

	"github.com/openabstractions/abstraction-identity/listen"
	inference "github.com/openabstractions/abstraction-inference/go"
	inferenceservice "github.com/openabstractions/abstraction-inference/go/service"
	router "github.com/openabstractions/abstraction-router/go"
)

// ServiceHost serves the provider's profiles on one endpoint, binding every
// caller by native Program proof and refusing any program outside its
// runtime designation.
type ServiceHost = inferenceservice.Host

// Admit is the inference.Admitter this provider runs after authority and
// request preflight: the image set loads itself, under the holder, once the
// image runs (PYTORCH-T11), and any other model is not served here.
func Admit(h *Host) inference.Admitter {
	return func(_ context.Context, _ *router.Host, name string) (string, bool) {
		if h.ServesImage(name) {
			return "", true
		}
		return "model:undeclared", false
	}
}

// ProviderConfig is the inference provider configuration pytorchd serves:
// the image set as the provider's image engine for its own router host, the
// runtime's decision standing for the caller's rights, and Admit.
func ProviderConfig(h *Host, report func(error)) inference.Config {
	var images inference.ImageEngine
	var imageHost *router.Host
	routes := router.New()
	if h != nil {
		images, imageHost = h.ImageEngine()
	}
	if imageHost != nil {
		// The provider routes each image request through its router, so the
		// router holds the image set's host; an empty router answers every
		// image request no_host "router:not-here".
		routes = router.New(imageHost)
	}
	return inference.Config{
		// The image set serves its router host in place of an HTTP
		// adapter; its results need Config.PrepareContentWrite.
		ImageEngine:     images,
		ImageEngineHost: imageHost,
		Router:          routes,
		// The runtime bound the application and decided its rules before it
		// forwarded; this endpoint admits that runtime's account alone.
		Decide: func(context.Context, inference.Subject, string, string) (string, error) { return "permitted", nil },
		Apply: func(context.Context, inference.Subject, string, string, string) (map[string]string, string) {
			return nil, "applied"
		},
		Admit:   Admit(h),
		OnError: report,
	}
}

// Listen serves the provider's inference provider on its runtime leaf as a one-hop
// leaf: calls admitted here use the local engine directly and refuse another
// native or remote OA delegation.
func Listen(provider *inference.Provider, runtimePrograms ...string) (*ServiceHost, error) {
	return inferenceservice.ListenDesignatedLeaf(provider, inference.ExecutionThisComputer, runtimePrograms...)
}

// imageOutputBytes is the caller's share of the request table, the bound
// the runtime asks one generated image to fit.
var imageOutputBytes = listen.NewRequestTable().CallerShareBytes()

// ImageOutputLimit is the bound of one published image: the caller's share,
// for an image of any type; no other profile's output is published here.
func ImageOutputLimit(profile, media string) (int64, bool) {
	if profile == "image" && media == "image/*" {
		return imageOutputBytes, true
	}
	return 0, false
}
