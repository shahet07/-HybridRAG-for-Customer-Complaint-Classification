import pandas as pd
import random

# Synthetic customer complaints dataset
categories = ['Billing', 'Technical Support', 'Account Management', 'Product Feedback', 'Shipping & Delivery']
resolutions = ['Refund issued', 'Issue escalated to engineering', 'Password reset link sent', 'Feedback logged', 'Replacement shipped', 'Agent explained policy', 'System restart advised']
urgency_levels = ['Low', 'Medium', 'High', 'Critical']

complaints_data = [
    ("I was charged twice for my subscription this month. This is unacceptable.", "Billing", "High", "Refund issued"),
    ("My app keeps crashing every time I try to upload a profile picture.", "Technical Support", "Medium", "Issue escalated to engineering"),
    ("I cannot log into my account. It says invalid password but I know it's right.", "Account Management", "High", "Password reset link sent"),
    ("The new UI update is really confusing. I can't find the settings menu anymore.", "Product Feedback", "Low", "Feedback logged"),
    ("I ordered a laptop 2 weeks ago and it's still not here. Tracking hasn't updated.", "Shipping & Delivery", "Critical", "Replacement shipped"),
    ("Why did my monthly bill increase by $5 without any notice?", "Billing", "Medium", "Agent explained policy"),
    ("The audio quality on the video calls is terrible since the last update.", "Technical Support", "High", "Issue escalated to engineering"),
    ("I want to change the email address associated with my account.", "Account Management", "Low", "Agent explained policy"),
    ("Please add a dark mode option. The bright white is hurting my eyes.", "Product Feedback", "Low", "Feedback logged"),
    ("My package arrived damaged. The box was torn and the product is dented.", "Shipping & Delivery", "High", "Replacement shipped"),
    ("I didn't authorize this transaction of $49.99 on my account.", "Billing", "Critical", "Refund issued"),
    ("The website is completely down for me. I'm getting a 500 internal server error.", "Technical Support", "Critical", "Issue escalated to engineering"),
    ("How do I delete my account permanently?", "Account Management", "Medium", "Agent explained policy"),
    ("I love the new features, but it would be great if we could export the reports to PDF.", "Product Feedback", "Low", "Feedback logged"),
    ("The delivery driver left my package in the rain. It's completely soaked.", "Shipping & Delivery", "High", "Replacement shipped"),
    ("Can I get a prorated refund if I cancel in the middle of the month?", "Billing", "Low", "Agent explained policy"),
    ("My Bluetooth headphones won't connect to the app anymore.", "Technical Support", "Medium", "System restart advised"),
    ("I accidentally created two accounts and need to merge them.", "Account Management", "Medium", "Issue escalated to engineering"),
    ("The mobile app drains my battery really fast. Please fix this.", "Product Feedback", "Medium", "Feedback logged"),
    ("My tracking number says delivered but there's nothing on my porch.", "Shipping & Delivery", "Critical", "Issue escalated to engineering"),
]

# Generate more synthetic data to make the vector search meaningful
for i in range(1, 81):
    template = random.choice(complaints_data)
    # Tweak slightly, not completely smart but enough for FAISS
    new_doc = f"{template[0]} (Instance {i})"
    complaints_data.append((new_doc, template[1], template[2], template[3]))

df = pd.DataFrame(complaints_data, columns=['complaint_text', 'category', 'urgency', 'resolution'])
df.to_csv("data.csv", index=False)
print(f"Generated {len(df)} synthetic customer complaints in data.csv")
