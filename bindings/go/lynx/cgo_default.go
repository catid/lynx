//go:build !lynx_custom_cgo

package lynx

/*
#cgo CFLAGS: -I${SRCDIR}/../../../include -I${SRCDIR}/../native/include -DLYNX_STATIC
#cgo linux LDFLAGS: -L${SRCDIR}/../native -L${SRCDIR}/../../../build -llynx -lstdc++ -lm
#cgo darwin LDFLAGS: -L${SRCDIR}/../native -L${SRCDIR}/../../../build -llynx -lc++ -lm
*/
import "C"
