import re
import ast
import os
import time
import pandas as pd
from groq import Groq
from typing import List
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import classification_report, accuracy_score
from dotenv import load_dotenv
from methods.prompting_templatesLlama import (
    STANDARD_TEMPLATE_LLAMA,
    COT_TEMPLATE_LLAMA,
    SPECIAL_COT_TEMPLATE_LLAMA,
    COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA,
    SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA
)

# Load environment variables from .env file
load_dotenv()


class VietnameseFactCheckPrompting:
    """
    Solve VietnameseFactChecking by Prompting Methods using Groq Llama models
    """

    def __init__(self, model_name="llama3-8b-8192", temperature=0, case="multi_evidences"):
        """
        Initialize with Groq client
        Available Llama models on Groq:
        - llama-3.1-70b-versatile
        - llama-3.1-8b-instant
        - llama-3.2-90b-text-preview
        - llama-3.2-11b-text-preview
        - llama-3.3-70b-versatile
        - llama3-groq-70b-8192-tool-use-preview
        - llama3-groq-8b-8192-tool-use-preview
        """
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))  # Lấy API key từ .env file
        self.model_name = model_name
        self.temperature = temperature
        self.case = case  # Use single_evidence or multi_evidences

    def fact_check_by_prompt(self, df, i, method="standard"):
        """
        Fact checking by Prompting with infinite retry on rate limit or transient errors.
        Methods: standard, CoT, special_CoT
        """
        if self.case == "single_evidence":
            template_uses = [COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA, SPECIAL_COT_TEMPLATE_SINGLE_EVIDENCE_LLAMA]
        else:
            template_uses = [COT_TEMPLATE_LLAMA, SPECIAL_COT_TEMPLATE_LLAMA]

        claim, evidences = self.extract_input(df, i)
        if method == "standard":
            prompt = STANDARD_TEMPLATE_LLAMA.format(claim=claim, evidences=evidences)
        elif method == "CoT":
            prompt = template_uses[0].format(claim=claim, evidences=evidences)
        elif method == "special_CoT":
            prompt = template_uses[1].format(claim=claim, evidences=evidences)

        attempt = 0
        while True:
            try:
                # Gọi API
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                        "role": "user",
                        "content": prompt,
                        }
                    ],
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=200,
                    top_p=1,
                    stream=False,
                )

                response_content = chat_completion.choices[0].message.content
                prediction = self.extract_prediction_from_response_content(response_content)

                return {
                    "origin_idx": i,
                    "index": df.loc[i, "index"],
                    "claim": claim,
                    "evidences": evidences,
                    method + "_pred": prediction,
                    "label": int(df.loc[i, "labels"]),
                }

            except Exception as e:
                error_msg = str(e).lower()
                attempt += 1
                if "rate limit" in error_msg or "429" in error_msg:
                    wait_time = (2 ** attempt) * 10
                    print(f"[Retry #{attempt}] Rate limit at index {i}. Waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"[ERROR] Non-retryable error at index {i}: {e}")
                    return {
                        "origin_idx": i,
                        "index": df.loc[i, "index"],
                        "claim": claim,
                        "evidences": evidences,
                        method + "_pred": None,
                        "label": int(df.loc[i, "labels"]),
                    }



    def get_predictions(self, df, method="standard", max_workers=1, batch_size=10, delay_between_batches=70):
        """
        Get FactCheck Predictions with batch processing and rate limiting

        Args:
            df: DataFrame with data
            method: Prompting method
            max_workers: Number of concurrent workers (recommended: 1-2)
            batch_size: Size of each batch (recommended: 10-50)
            delay_between_batches: Seconds to wait between batches (recommended: 15-60)
        """
        print(f"Processing {len(df)} rows with batch processing:")
        print(f"- Batch size: {batch_size}")
        print(f"- Max workers: {max_workers}")
        print(f"- Delay between batches: {delay_between_batches}s")

        all_results = []
        total_batches = (len(df) + batch_size - 1) // batch_size

        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(df))
            batch_df = df.iloc[start_idx:end_idx].copy()

            print(f"\n--- Batch {batch_idx + 1}/{total_batches} ---")
            print(f"Processing rows {start_idx}-{end_idx - 1} ({len(batch_df)} items)")

            batch_start_time = time.time()

            # Process batch with ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Create futures for this batch
                futures = []
                for i in range(len(batch_df)):
                    actual_idx = start_idx + i
                    future = executor.submit(self.fact_check_by_prompt, df, actual_idx, method=method)
                    futures.append(future)

                # Collect results
                batch_results = []
                for future in futures:
                    try:
                        result = future.result()
                        batch_results.append(result)
                    except Exception as e:
                        print(f"Error getting result: {e}")

            batch_end_time = time.time()
            batch_duration = batch_end_time - batch_start_time

            # Calculate statistics for this batch
            successful = sum(1 for r in batch_results if r[method + "_pred"] is not None)
            errors = len(batch_results) - successful


            print(f"Batch {batch_idx + 1} completed in {batch_duration:.1f}s")
            print(f"Success: {successful}/{len(batch_results)} ({successful / len(batch_results) * 100:.1f}%)")
            
            if errors > 0:
                print(f"Other errors: {errors}")

            all_results.extend(batch_results)

            # Wait between batches (except for the last batch)
            if batch_idx < total_batches - 1:
                print(f"Waiting {delay_between_batches}s before next batch...")
                time.sleep(delay_between_batches)

        print(f"\n=== PROCESSING COMPLETED ===")
        print(f"Total processed: {len(all_results)} items")

        return all_results


    def evaluation(self, prediction_results, method="standard"):
        """
        Enhanced evaluation with error statistics
        """
        # Separate different types of results
        successful_results = []
        rate_limit_errors = 0
        other_errors = 0

        for result in prediction_results:
            pred = result[method + "_pred"]
            if pred is None:
                other_errors += 1
            elif isinstance(pred, str) and ("RATE_LIMIT" in pred or "ERROR" in pred):
                rate_limit_errors += 1
            else:
                successful_results.append(result)

        total_requests = len(prediction_results)
        successful_count = len(successful_results)

        print("\n" + "=" * 50)
        print("PROCESSING STATISTICS")
        print("=" * 50)
        print(f"Total requests: {total_requests}")
        print(f"Successful: {successful_count} ({successful_count / total_requests * 100:.1f}%)")
        print(f"Rate limit errors: {rate_limit_errors}")
        print(f"Other errors: {other_errors}")

        if successful_count == 0:
            print("\n❌ No valid predictions found!")
            return

        # Calculate accuracy only on successful predictions
        labels = [x["label"] for x in successful_results]
        predictions = [x[method + "_pred"] for x in successful_results]

        print("\n" + "=" * 50)
        print("CLASSIFICATION RESULTS")
        print("=" * 50)
        print("Classification report:")
        print(classification_report(
            labels, predictions, target_names=["Support", "Refute", "NEI"], digits=4))
        print(f"\nAccuracy score: {accuracy_score(labels, predictions):.4f}")

    def extract_input(self, df, i):
        """
        Extract claim and evidences from DataFrame by index
        """
        claim = df.loc[i, "Statement"]
        if self.case == "single_evidence":
            evidences = df.loc[i, "Evidence"]
        else:
            evidences = ast.literal_eval(df.loc[i, "Evidence_List"])
            evidences = "\n".join([f"Evidence {i + 1}: {evidence}"
                                   for i, evidence in enumerate(evidences)])

        return claim, evidences

    def extract_prediction_from_response_content(self, response_content):
        """
        Extract label from response content
        """
        label_pattern = r'LABEL:\s*(\d+)'
        match = re.search(label_pattern, response_content)
        if match:
            return int(match.group(1))
        return None

    def extract_prediction_from_response(self, response):
        """
        Compatibility method for the old interface
        """
        if hasattr(response, 'content'):
            return self.extract_prediction_from_response_content(response.content)
        else:
            return self.extract_prediction_from_response_content(str(response))
