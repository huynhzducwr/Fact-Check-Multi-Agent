STANDARD_TEMPLATE_GEMINI = """
Instructions:
- Fact-check the following claim using the provided evidence.
- Classify the claim into one of three categories:
  0: Support – the claim is true and fully supported by the evidence.
  1: Refute – the claim is false and contradicted by the evidence.
  2: Not Enough Information – the evidence is insufficient to verify the claim.

Input:
CLAIM: {claim}
EVIDENCE: {evidences}

Output format:
LABEL: 0 or LABEL: 1 or LABEL: 2  
Only output this final label. Do not add any explanation or extra text.
"""
COT_TEMPLATE_GEMINI = """
Claim: {claim}
Evidences:
{evidences}

Task:
- Evaluate the claim based on the evidence.
- Think step-by-step using logical reasoning and factual verification.
- Avoid subjective assumptions.

Classification:
0: Support – the claim is true and fully supported by the evidence.
1: Refute – the claim is false and contradicted by the evidence.
2: Not Enough Information – the evidence is insufficient to verify the claim.

Final instruction:
Take a deep breath and reason step-by-step.  
End your response with exactly one of the following formats: LABEL: 0 / LABEL: 1 / LABEL: 2  
Do not include any explanation after the label.
"""
COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI = """
Claim: {claim}
A single evidence:
{evidences}

Task:
- Predict the accuracy of the claim based on this evidence.
- Use logical, step-by-step thinking.
- Do not make subjective assumptions.

Classification:
0: Support – true and fully supported.
1: Refute – false and contradicted.
2: Not Enough Information – cannot be verified.

Final instruction:
Work step-by-step and end with: LABEL: 0 / LABEL: 1 / LABEL: 2  
Do not include any explanation after the label.
"""
SPECIAL_COT_TEMPLATE_GEMINI = """
You will be presented with multiple evidences followed by a claim.  
Your task is to fact-check the claim using only the evidence provided.

CLAIM: {claim}
EVIDENCES:
{evidences}

Label definitions:
0: Support – claim is true and fully supported.
1: Refute – claim is false and contradicted.
2: Not Enough Information – evidence is insufficient.

Think step-by-step.  
Output format must be exactly one of the following:
LABEL: 0  
LABEL: 1  
LABEL: 2  
Do not add any explanation or comments after the label.
"""
SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_GEMINI = """
You will be presented with a single evidence and a claim.  
Your task is to classify the claim based only on the evidence.

CLAIM: {claim}
EVIDENCE:
{evidences}

Label definitions:
0: Support – claim is true and fully supported.
1: Refute – claim is false and contradicted.
2: Not Enough Information – evidence is insufficient.

Take a deep breath and reason step-by-step.  
Your final output must be: LABEL: 0 / LABEL: 1 / LABEL: 2  
Do not write anything else after the label.
"""
