import pptx
import sys

def update_presentation(template_path, output_path):
    prs = pptx.Presentation(template_path)
    
    # Slide 2: How the System Works
    slide2 = prs.slides[1]
    for shape in slide2.shapes:
        if not shape.has_text_frame:
            continue
        if "69" not in shape.name: # skip title
            shape.text = ("Inputs: Customer demographics (Age, Income), repayment history "
                          "(Missed Payments, Account Tenure), and credit utilization.\n\n"
                          "Decision Logic: An XGBoost and Logistic Regression predictive model "
                          "identifies customers at elevated risk of delinquency.\n\n"
                          "Actions: Trigger proactive 6-week pilot outreach campaigns (SMS/email) "
                          "to offer tailored payment plans to high-risk segments.\n\n"
                          "Learning: Monitor the pilot group for a target 10-15% reduction in "
                          "delinquency to iteratively improve the model.")
            break
            
    # Slide 3: Role of Agentic AI
    slide3 = prs.slides[2]
    for shape in slide3.shapes:
        if not shape.has_text_frame:
            continue
        if "81" not in shape.name: # skip title
            shape.text = ("Autonomous Actions: Automatically sending targeted reminder emails and SMS "
                          "messages based on model risk scores to groups like those under 30 with 2+ missed payments.\n\n"
                          "Human Oversight: Using SHAP (SHapley Additive exPlanations) values to provide "
                          "human agents with transparent reasons for risk scores, allowing them to review "
                          "and offer personalized hardship plans responsibly.")
            break

    # Slide 4: Responsible AI Guardrails
    slide4 = prs.slides[3]
    for shape in slide4.shapes:
        if not shape.has_text_frame:
            continue
        if "88" not in shape.name: # skip title
            shape.text = ("Fairness Checks: Evaluating performance metrics across demographic segments "
                          "(e.g., Age, Income) to ensure no disproportionate flagging.\n\n"
                          "Explainability: Utilizing SHAP analysis to make model predictions fully transparent "
                          "and explainable globally and locally.\n\n"
                          "Supportive Focus: Designing interventions for financial counseling and support "
                          "rather than punitive actions, building customer trust.")
            break
            
    # Slide 5: Expected Business Impact
    slide5 = prs.slides[4]
    for shape in slide5.shapes:
        if not shape.has_text_frame:
            continue
        if "94" not in shape.name: # skip title
            shape.text = ("Quantitative:\n"
                          "- Aiming for a 10-15% reduction in delinquency within the pilot group.\n"
                          "- Improving resource allocation efficiency by focusing on the most high-risk customers.\n\n"
                          "Qualitative:\n"
                          "- Enhancing customer trust through proactive, supportive outreach.\n"
                          "- Ensuring fairness through ethical model practices.\n"
                          "- Enabling scalable, data-driven debt management.")
            break
            
    # Slide 6: Key Drivers of Risk (Model Transparency)
    slide6 = prs.slides[5]
    for shape in slide6.shapes:
        if not shape.has_text_frame:
            continue
        if "Title" in shape.name:
            shape.text = "Key Drivers of Risk (Model Transparency)"
        elif "Text Placeholder" in shape.name:
            shape.text = ("Top Predictors: SHAP analysis reveals that Income, Age, and Credit Utilization "
                          "are the most influential factors determining delinquency risk overall.\n\n"
                          "Individual Explainability: The system explains individual predictions "
                          "(e.g., protecting long-tenured accounts that may otherwise be flagged) "
                          "to ensure transparent and fair decision-making.")

    prs.save(output_path)
    print(f"Presentation saved successfully to {output_path}")

if __name__ == '__main__':
    update_presentation("Presentation_Template.pptx", "Management_Presentation.pptx")
