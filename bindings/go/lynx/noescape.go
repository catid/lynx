//go:build go1.24

package lynx

// Synchronous calls retain no Go memory and never call back into Go.

/*
#cgo noescape lynx_encode_shards
#cgo nocallback lynx_encode_shards
#cgo noescape lynx_verify_shards
#cgo nocallback lynx_verify_shards
#cgo noescape lynx_correct_errors
#cgo nocallback lynx_correct_errors
#cgo noescape lynx_recover_erasures
#cgo nocallback lynx_recover_erasures
#cgo noescape lynx_requirements
#cgo nocallback lynx_requirements
#cgo noescape repair_slices
#cgo nocallback repair_slices
#cgo noescape repair_flat
#cgo nocallback repair_flat
#cgo noescape locate
#cgo nocallback locate
#cgo noescape digest
#cgo nocallback digest
*/
import "C"
