
STANDARD_TEMPLATE = """
Instructions:
1. Fact check the claim based on the provided evidence.
2. Use these labels:
    - Support (0): The claim is true and fully supported by evidences.
    - Refute (1): The claim is false and contradicted by the evidence. 
    - Not Enough Information (2): The claim contains content that is not covered by the evidence, making it impossible to determine its accuracy.
3. Output format must be exactly: LABEL: number (where number is 0, 1, or 2)

Input:
CLAIM: {claim}
EVIDENCES: {evidences}
"""

COT_TEMPLATE = """
Create Prediction and Explanation:

1. Claim: {claim}
2. Evidences: 
{evidences}

Input requirements:
Predict the accuracy of the following claim based on the provided evidences.

Output format:
- Support (0): The claim is true and fully supported by evidences.
- Refute (1): The claim is false and contradicted by the evidence. 
- Not Enough Information (2): The claim contains content that is not covered by the evidence, making it impossible to determine its accuracy.

Task description:
- Let's think step-by-step based on logical reasoning and factual verification
- Only consider the provided evidence to classify the claim
- Avoid subjective assumptions or personal interpretations
- Remember to end your response with LABEL: number
"""

COT_TEMPLATE_SINGLE_EVIDENCE = """
Create Prediction and Explanation:

1. Claim: {claim}
2. A evidence:
{evidences}

Input requirements:
Predict the accuracy of the following claim based on the provided evidence.

Output format:
- Explanation: [Your step-by-step reasoning here]
- Support (0): The claim is true and fully supported by the evidence.
- Refute (1): The claim is false and contradicted by the evidence. 
- Not Enough Information (2): The claim contains content that is not covered by the evidence, making it impossible to determine its accuracy.

Task description:
- Let's think step-by-step based on logical reasoning and factual verification
- Only consider the provided evidence to classify the claim
- Avoid subjective assumptions or personal interpretations
- Remember to end your response with LABEL: number
"""

SPECIAL_COT_TEMPLATE = """
You will be presented with multiple evidences, followed by a claim.
Your task is to fact-check the claim based on the provided evidences. 
You must categorize the claim into one of three categories: 
- Support (0): Choose this if the claim is true and fully supported by evidences.
- Refute (1): Choose this if the claim is false and contradicted by the evidence.
- Not Enough Information (2): Choose this if the claim contains content that is not covered by evidences, making it impossible to determine its accuracy.

Input:
CLAIM: {claim}
EVIDENCES: 
{evidences}

Take a deep breath and work on this problem step-by-step!
Remember to end your response with LABEL: number
"""

SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE = """
You will be presented with a single evidence, followed by a claim.
Your task is to fact-check the claim based on the provided evidence. 
You must categorize the claim into one of three categories: 
- Support (0): Choose this if the claim is true and fully supported by the evidence.
- Refute (1): Choose this if the claim is false and contradicted by the evidence.
- Not Enough Information (2): Choose this if the claim contains content that is not covered by the evidence, making it impossible to determine its accuracy.

Input:
CLAIM: {claim}
A EVIDENCE: 
{evidences}

Take a deep breath and work on this problem step-by-step!

Output should follow this format:
Explanation: [Your detailed reasoning process]
LABEL: [0 | 1 | 2]              

Remember to end your response with LABEL: number
"""