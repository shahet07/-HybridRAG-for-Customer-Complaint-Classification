import ollama
import json

class ComplaintEngine:
    def __init__(self):
        self.model = 'llama3.2'
        
    def classify_complaint(self, query: str, context_results: list) -> dict:
        context_str = "Historical Context (similar complaints):\n"
        for i, res in enumerate(context_results):
            context_str += f"- Complaint: {res['complaint_text']} | Category: {res['category']} | Urgency: {res['urgency']} | Resol: {res['resolution']}\n"
            
        prompt = f"""You are a customer support AI for our company. A user has submitted a new complaint.
Please provide a structured classification based on the history provided.

Context:
{context_str}

New Complaint: {query}"""

        schema = {
            "category": "string - category of complaint (e.g., Billing)",
            "urgency": "string - urgency level (Low, Medium, High, Critical)",
            "reasoning": "string - why you classified it this way",
            "suggested_resolution": "string - proposed action"
        }

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": f"You are a specialized AI. Output your classification ONLY as valid JSON exactly matching this schema: {json.dumps(schema)}"},
                {"role": "user", "content": prompt}
            ],
            format='json'
        )
        
        return json.loads(response['message']['content'])
