package transcoder_test

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/innovative-io/io-dicom/dictionary/tags"
	"github.com/innovative-io/io-dicom/dictionary/transfersyntax"
	"github.com/innovative-io/io-dicom/media"
	"github.com/innovative-io/io-dicom/transcoder"
)

func u16Tag(g, e uint16, vr string, v uint16) *media.DICOMTag {
	b := make([]byte, 2)
	binary.LittleEndian.PutUint16(b, v)
	return &media.DICOMTag{Group: g, Element: e, VR: vr, Length: 2, Data: b}
}

func strTag(g, e uint16, vr, s string) *media.DICOMTag {
	b := []byte(s)
	if len(b)%2 == 1 {
		if vr == "UI" {
			b = append(b, 0x00)
		} else {
			b = append(b, ' ')
		}
	}
	return &media.DICOMTag{Group: g, Element: e, VR: vr, Length: uint32(len(b)), Data: b}
}

func buildBaseImage(ts *transfersyntax.TransferSyntax, photo string, spp, rows, cols, bitsAlloc, bitsStored, planar uint16, px []byte) media.DICOMObject {
	obj := media.NewEmptyDCMObj()
	obj.SetTransferSyntax(ts)
	obj.SetExplicitVR(ts.UID != transfersyntax.ImplicitVRLittleEndian.UID)
	obj.Add(strTag(0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"))
	obj.Add(strTag(0x0008, 0x0018, "UI", "1.2.826.0.1.3680043.10.1.1"))
	obj.Add(u16Tag(0x0028, 0x0002, "US", spp))
	obj.Add(strTag(0x0028, 0x0004, "CS", photo))
	if planar > 0 || spp == 3 {
		obj.Add(u16Tag(0x0028, 0x0006, "US", planar))
	}
	obj.Add(u16Tag(0x0028, 0x0010, "US", rows))
	obj.Add(u16Tag(0x0028, 0x0011, "US", cols))
	obj.Add(u16Tag(0x0028, 0x0100, "US", bitsAlloc))
	obj.Add(u16Tag(0x0028, 0x0101, "US", bitsStored))
	obj.Add(u16Tag(0x0028, 0x0102, "US", bitsStored-1))
	obj.Add(u16Tag(0x0028, 0x0103, "US", 0))
	vr := "OW"
	if bitsAlloc <= 8 {
		vr = "OB"
	}
	obj.Add(&media.DICOMTag{Group: 0x7FE0, Element: 0x0010, VR: vr, Length: uint32(len(px)), Data: px})
	return obj
}

// TestImplicitVRLEToJPEGLosslessSV1 verifies Implicit VR LE -> JPEG Lossless SV1
// updates ExplicitVR, normalizes dictionary multi-VRs, re-encodes explicit-length
// sequences, and round-trips bit-exact.
func TestImplicitVRLEToJPEGLosslessSV1(t *testing.T) {
	rows, cols := uint16(16), uint16(16)
	px := make([]byte, int(rows)*int(cols)*2)
	for i := 0; i < int(rows)*int(cols); i++ {
		binary.LittleEndian.PutUint16(px[i*2:], uint16((i*137)&0x0FFF))
	}
	obj := buildBaseImage(transfersyntax.ImplicitVRLittleEndian, "MONOCHROME2", 1, rows, cols, 16, 12, 0, px)
	// Add a dictionary multi-VR tag (OB/OW), unknown private tag, and explicit-length SQ.
	obj.Add(&media.DICOMTag{Group: 0x0019, Element: 0x1001, VR: "", Length: 4, Data: []byte("PRIV")})
	seqItem := media.NewEmptyDCMObj()
	seqItem.SetExplicitVR(false)
	seqItem.Add(strTag(0x0008, 0x0100, "SH", "CODE1"))
	itemTag := &media.DICOMTag{}
	itemTag.WriteSeq(0xFFFE, 0xE000, seqItem)
	seqObj := media.NewEmptyDCMObj()
	seqObj.SetExplicitVR(false)
	seqObj.Add(itemTag)
	sqTag := &media.DICOMTag{}
	sqTag.WriteSeq(0x0008, 0x1115, seqObj)
	obj.Add(sqTag)

	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.JPEGLosslessSV1); err != nil {
		t.Fatalf("transcode Implicit VR LE -> JPEGLosslessSV1 failed: %v", err)
	}
	if !obj.IsExplicitVR() {
		t.Fatalf("expected ExplicitVR=true after transcoding to JPEGLosslessSV1")
	}
	raw := obj.WriteToBytes()
	if len(raw) == 0 {
		t.Fatalf("WriteToBytes returned empty bytes")
	}
	reloaded, err := media.NewDCMObjFromBytes(raw)
	if err != nil {
		t.Fatalf("NewDCMObjFromBytes failed on transcoded Implicit VR LE: %v", err)
	}
	if err := transcoder.ChangeTransferSyntax(reloaded, transfersyntax.ExplicitVRLittleEndian); err != nil {
		t.Fatalf("decompress failed: %v", err)
	}
	gotPx := reloaded.GetTag(tags.PixelData).Data
	if !bytes.Equal(gotPx, px) {
		t.Fatalf("pixel data mismatch after Implicit VR LE -> SV1 -> EVLE roundtrip")
	}
}

// TestPaletteColorRoundTrip verifies PALETTE COLOR (SamplesPerPixel=1), even with
// PlanarConfiguration=1 (like OT-PAL-8-face.dcm), does not triple pixel buffer or panic.
func TestPaletteColorRoundTrip(t *testing.T) {
	rows, cols := uint16(32), uint16(24)
	px := make([]byte, int(rows)*int(cols))
	for i := range px {
		px[i] = byte((i * 7) & 0xFF)
	}
	for _, planar := range []uint16{0, 1} {
		obj := buildBaseImage(transfersyntax.ExplicitVRLittleEndian, "PALETTE COLOR", 1, rows, cols, 8, 8, planar, px)
		if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.JPEGLosslessSV1); err != nil {
			t.Fatalf("PALETTE COLOR (planar=%d) -> SV1 failed: %v", planar, err)
		}
		if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.ExplicitVRLittleEndian); err != nil {
			t.Fatalf("PALETTE COLOR (planar=%d) -> EVLE failed: %v", planar, err)
		}
		got := obj.GetTag(tags.PixelData).Data
		if !bytes.Equal(got, px) {
			t.Fatalf("PALETTE COLOR (planar=%d) mismatch: got %d bytes, want %d bytes", planar, len(got), len(px))
		}
	}
}

// TestPlanarRGBUpdatesPlanarConfigurationTag verifies PlanarConfiguration=1 RGB
// deplanarizes pixels AND updates tag (0028,0006) to 0.
func TestPlanarRGBUpdatesPlanarConfigurationTag(t *testing.T) {
	rows, cols := uint16(8), uint16(8)
	n := int(rows) * int(cols)
	planarPx := make([]byte, n*3)
	interleavedPx := make([]byte, n*3)
	for i := 0; i < n; i++ {
		r, g, b := byte(i), byte(255-i), byte((i*3)&0xFF)
		planarPx[i] = r
		planarPx[n+i] = g
		planarPx[2*n+i] = b
		interleavedPx[3*i] = r
		interleavedPx[3*i+1] = g
		interleavedPx[3*i+2] = b
	}
	obj := buildBaseImage(transfersyntax.ExplicitVRLittleEndian, "RGB", 3, rows, cols, 8, 8, 1, planarPx)
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.JPEGLosslessSV1); err != nil {
		t.Fatalf("planar RGB -> SV1 failed: %v", err)
	}
	if pc := obj.GetUint16(tags.PlanarConfiguration); pc != 0 {
		t.Fatalf("expected PlanarConfiguration=0 after deplanarizing, got %d", pc)
	}
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.ExplicitVRLittleEndian); err != nil {
		t.Fatalf("SV1 -> EVLE failed: %v", err)
	}
	if got := obj.GetTag(tags.PixelData).Data; !bytes.Equal(got, interleavedPx) {
		t.Fatalf("deplanarized RGB pixel mismatch")
	}
}

// TestMultiFragmentSingleFrameJPEGLossless verifies a single-frame JPEG Lossless
// stream split across multiple DICOM fragments decompresses cleanly.
func TestMultiFragmentSingleFrameJPEGLossless(t *testing.T) {
	rows, cols := uint16(32), uint16(32)
	px := make([]byte, int(rows)*int(cols)*2)
	for i := 0; i < int(rows)*int(cols); i++ {
		binary.LittleEndian.PutUint16(px[i*2:], uint16((i*97)&0xFFFF))
	}
	obj := buildBaseImage(transfersyntax.ExplicitVRLittleEndian, "MONOCHROME2", 1, rows, cols, 16, 16, 0, px)
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.JPEGLosslessSV1); err != nil {
		t.Fatalf("compress failed: %v", err)
	}
	// Split the single encapsulated JPEG fragment into two even-length fragments.
	var pxIdx int
	for i := 0; i < obj.TagCount(); i++ {
		if t := obj.GetTagAt(i); t.Group == 0x7FE0 && t.Element == 0x0010 {
			pxIdx = i
			break
		}
	}
	frag := obj.GetTagAt(pxIdx + 2)
	mid := (len(frag.Data) / 2) &^ 1
	part1 := append([]byte(nil), frag.Data[:mid]...)
	part2 := append([]byte(nil), frag.Data[mid:]...)
	frag.Data = part1
	frag.Length = uint32(len(part1))
	obj.SetTag(pxIdx+2, frag)
	obj.InsertTag(pxIdx+3, &media.DICOMTag{Group: 0xFFFE, Element: 0xE000, VR: "DL", Length: uint32(len(part2)), Data: part2})

	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.ExplicitVRLittleEndian); err != nil {
		t.Fatalf("multi-fragment decompress failed: %v", err)
	}
	if got := obj.GetTag(tags.PixelData).Data; !bytes.Equal(got, px) {
		t.Fatalf("multi-fragment decoded pixel mismatch")
	}
}

// TestFailedTranscodeDoesNotCorruptObject verifies a failed encode leaves
// encapsulated pixel data intact and never panics on subsequent calls.
func TestFailedTranscodeDoesNotCorruptObject(t *testing.T) {
	// 32-bit pixel data: Deflated -> JPEG Lossless (2..16-bit only) must fail cleanly without mutating obj.
	rows, cols := uint16(8), uint16(8)
	px := make([]byte, int(rows)*int(cols)*4)
	for i := range px {
		px[i] = byte(i)
	}
	obj := buildBaseImage(transfersyntax.ExplicitVRLittleEndian, "MONOCHROME2", 1, rows, cols, 32, 32, 0, px)
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.DeflatedImageFrameCompression); err != nil {
		t.Fatalf("Deflated encode failed: %v", err)
	}
	origTags := obj.TagCount()
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.JPEGLosslessSV1); err == nil {
		t.Fatalf("expected 32-bit JPEG Lossless encode to fail")
	}
	if obj.TagCount() != origTags {
		t.Fatalf("failed transcode mutated tag count: got %d, want %d", obj.TagCount(), origTags)
	}
	// Subsequent decompress to EVLE must succeed without panicking and preserve pixels.
	if err := transcoder.ChangeTransferSyntax(obj, transfersyntax.ExplicitVRLittleEndian); err != nil {
		t.Fatalf("decompress after failed transcode failed: %v", err)
	}
	if got := obj.GetTag(tags.PixelData).Data; !bytes.Equal(got, px) {
		t.Fatalf("pixel mismatch after failed transcode + decompress")
	}
}
