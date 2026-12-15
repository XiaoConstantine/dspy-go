package core_test

import (
	"fmt"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

type questionInput struct {
	Question string `dspy:"question,required" description:"The question to answer"`
}

type answerOutput struct {
	Answer string `dspy:"answer" description:"A concise answer" prefix:"Answer:"`
}

func ExampleSignatureOf() {
	signature := core.SignatureOf[questionInput, answerOutput]().
		WithInstruction("Answer briefly.")

	fmt.Println(signature.Instruction)
	fmt.Printf("%s -> %s\n", signature.Inputs[0].Name, signature.Outputs[0].Name)
	fmt.Println(signature.Outputs[0].Prefix)

	// Output:
	// Answer briefly.
	// question -> answer
	// Answer:
}
