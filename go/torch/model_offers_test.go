package torch

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"github.com/openabstractions/abstraction-provider-kit/go/modeloffers"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
)

func TestEmbeddedImageOffersMatchRunnableTorchSets(t *testing.T) {
	doc, err := modeloffers.DecodeFiles(imageOffersJSON, imageOfferDetailsJSON)
	if err != nil {
		t.Fatal(err)
	}
	offers := make(map[string]registration.ModelOffer, len(doc.Offers))
	for _, offer := range doc.Offers {
		if _, exists := offers[offer.Model]; exists {
			t.Fatalf("repeated offer for %q", offer.Model)
		}
		offers[offer.Model] = offer
	}

	// Fingerprints of the exact ordered legacy runtime file tables at
	// 2a3cfda325, including local locators, source overrides and Git checks.
	legacy := map[string]string{
		"flux2-klein-4b":         "b0fb30ab7fbd058820b1566ce5cbab92764cd843afa01a6b5aa8e0b0e17b9de8",
		"flux2-klein-4b-compact": "295fdcc988f13fe9a0ac0d55501c5fdb441b7b9e4bb555f9aa8cb93191ac36fd",
		"z-image-turbo":          "bfa54f8f989a80eedb993c3d0d89c8605b2398ba6f84574239c0e4f2c5e169b2",
	}
	for _, set := range TorchModelSets {
		offer, offered := offers[set.Name]
		if set.Profile != torchProfileImage {
			if offered {
				t.Fatalf("model %q entered the standalone picture offers", set.Name)
			}
			continue
		}
		want, known := legacy[set.Name]
		if !offered || !known || offer.Engine != "pytorch" ||
			len(offer.Modalities) != 1 || offer.Modalities[0] != set.Profile ||
			len(set.Files) != 10 || len(offer.Files) != len(set.Files) {
			t.Fatalf("standalone offer does not match runnable image set %q", set.Name)
		}
		// A measured number is the offer's peak, the whole launch's need.
		if r := doc.Of(offer).Resources; r != nil && (r.Peak == nil || *r.Peak != set.Lease) {
			t.Fatalf("offer %q leases other than its set", set.Name)
		}
		t.Run(set.Name, func(t *testing.T) {
			for i, file := range set.Files {
				declared := offer.Files[i]
				sourcePath := file.SourcePath
				if sourcePath == "" {
					sourcePath = file.Locators[len(file.Locators)-1]
				}
				source := file.Source + "/resolve/" + file.Revision + "/" + sourcePath
				if declared.Role != file.Role || declared.Name != file.Name || declared.Artifact.Size != file.Size ||
					declared.Artifact.Digest != "sha256:"+file.SHA256 || offer.License != file.License ||
					len(declared.Sources) != 1 || declared.Sources[0].Scheme != "https" ||
					declared.Sources[0].Credential != "" || declared.Sources[0].Locator != source {
					t.Errorf("offer file %d (%s) differs from its runtime file", i, file.Role)
				}
			}
			data, err := json.Marshal(set.Files)
			if err != nil {
				t.Fatal(err)
			}
			if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != want {
				t.Errorf("runtime file table changed: got %s, want %s", got, want)
			}
		})
		delete(offers, set.Name)
		delete(legacy, set.Name)
	}
	if len(offers) != 0 || len(legacy) != 0 {
		t.Fatal("embedded offers, runnable model sets, and legacy tables do not form a bijection")
	}
}
