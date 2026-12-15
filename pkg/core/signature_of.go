package core

import (
	"reflect"
	"strings"

	"github.com/XiaoConstantine/dspy-go/pkg/internal/structtag"
)

// SignatureOf derives a fresh Signature from the exported fields of two structs
// or pointers to structs. Field names default to lowercase. A dspy tag overrides
// the name and can mark a field optional or required. Pointers default to optional.
// The description, prefix and enum tags customize the corresponding Field values.
func SignatureOf[I, O any]() Signature {
	var sig Signature
	for _, f := range structFields(reflect.TypeFor[I]()) {
		sig.Inputs = append(sig.Inputs, InputField{Field: f})
	}
	for _, f := range structFields(reflect.TypeFor[O]()) {
		if f.Prefix == "" {
			f.Prefix = f.Name + ":"
		}
		sig.Outputs = append(sig.Outputs, OutputField{Field: f})
	}
	return sig
}

func structFields(t reflect.Type) []Field {
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return nil
	}
	fields := make([]Field, 0, t.NumField())
	for sf := range t.Fields() {
		if !sf.IsExported() {
			continue
		}
		name, presence := structtag.Parse(sf)
		f := Field{
			Name: name, GoType: sf.Type, Type: FieldTypeText,
			Prefix: sf.Tag.Get("prefix"), Description: sf.Tag.Get("description"),
			Optional: presence == "optional" || (presence == "" && sf.Type.Kind() == reflect.Pointer),
		}
		if f.Description == "" {
			f.Description = sf.Name
		}
		ft := sf.Type
		if ft.Kind() == reflect.Pointer {
			ft = ft.Elem()
		}
		if ft == reflect.TypeFor[[]byte]() {
			f.Type = FieldTypeImage
		}
		var values []string
		for item := range strings.SplitSeq(sf.Tag.Get("enum"), ",") {
			if value := strings.TrimSpace(item); value != "" {
				values = append(values, value)
			}
		}
		f.enum = encodeEnum(values)
		fields = append(fields, f)
	}
	return fields
}
