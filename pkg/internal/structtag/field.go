// Package structtag shares DSPy field naming between signatures and map conversion.
package structtag

import (
	"reflect"
	"strings"
)

// Parse returns the wire name and the last explicit required/optional override.
func Parse(field reflect.StructField) (name, presence string) {
	name, options, _ := strings.Cut(field.Tag.Get("dspy"), ",")
	if name == "" {
		name = strings.ToLower(field.Name)
	}
	for option := range strings.SplitSeq(options, ",") {
		switch value := strings.TrimSpace(option); value {
		case "required", "optional":
			presence = value
		}
	}
	return name, presence
}
