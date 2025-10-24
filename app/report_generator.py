"""
PDF Report Generator for Heart Disease Predictions
"""
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from datetime import datetime
from typing import List, Dict
from app.schema import PatientData
from app.config import REPORT_PATH
from app.utils import logger


def generate_pdf_report(
    patient_data: PatientData,
    prediction: int,
    probability: float,
    recommendations: List[str],
    model_meta: Dict
) -> str:
    """
    Generate comprehensive PDF health report
    
    Args:
        patient_data: Patient information
        prediction: Prediction result (0 or 1)
        probability: Confidence probability
        recommendations: List of health recommendations
        model_meta: Model metadata
    
    Returns:
        Path to generated PDF file
    """
    try:
        doc = SimpleDocTemplate(REPORT_PATH, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            alignment=1,  # Center alignment
            textColor=colors.HexColor('#2c3e50')
        )
        story.append(Paragraph("🩺 Heart Disease Prediction Report", title_style))
        story.append(Spacer(1, 20))
        
        # Report Date
        date_style = ParagraphStyle(
            'DateStyle',
            parent=styles['Normal'],
            fontSize=10,
            alignment=1,
            textColor=colors.grey
        )
        report_date = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        story.append(Paragraph(f"Generated on: {report_date}", date_style))
        story.append(Spacer(1, 30))
        
        # Prediction Result
        result_text = "⚠️ Heart Disease Risk Detected" if prediction == 1 else "✅ No Heart Disease Detected"
        result_color = colors.red if prediction == 1 else colors.green
        result_style = ParagraphStyle(
            'Result',
            parent=styles['Normal'],
            fontSize=16,
            textColor=result_color,
            spaceAfter=15,
            fontName='Helvetica-Bold',
            alignment=1
        )
        story.append(Paragraph(result_text, result_style))
        
        # Confidence Score
        confidence_style = ParagraphStyle(
            'Confidence',
            parent=styles['Normal'],
            fontSize=14,
            spaceAfter=20,
            alignment=1
        )
        story.append(Paragraph(f"Confidence Level: {probability:.1f}%", confidence_style))
        story.append(Spacer(1, 30))
        
        # Important Disclaimer
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=10,
            textColor=colors.HexColor('#e74c3c'),
            spaceAfter=20,
            alignment=1,
            fontName='Helvetica-Bold'
        )
        story.append(Paragraph(
            "⚠️ IMPORTANT: This is a screening tool only. Please consult with a qualified healthcare professional for proper medical diagnosis.",
            disclaimer_style
        ))
        story.append(Spacer(1, 20))
        
        # Patient Information Table
        patient_info_data = [
            ['Parameter', 'Value', 'Unit'],
            ['Age', str(patient_data.age), 'years'],
            ['Sex', 'Male' if patient_data.sex == 1 else 'Female', ''],
            ['Chest Pain Type', str(patient_data.chest_pain_type), '0-3 scale'],
            ['Resting Blood Pressure', str(patient_data.resting_blood_pressure), 'mm Hg'],
            ['Cholesterol', str(patient_data.cholesterol), 'mg/dl'],
            ['Fasting Blood Sugar', 'High (>120)' if patient_data.fasting_blood_sugar == 1 else 'Normal', 'mg/dl'],
            ['Resting ECG', str(patient_data.resting_ecg), '0-2 scale'],
            ['Max Heart Rate', str(patient_data.max_heart_rate), 'bpm'],
            ['Exercise Angina', 'Yes' if patient_data.exercise_angina == 1 else 'No', ''],
            ['Oldpeak', str(patient_data.oldpeak), 'ST depression'],
            ['ST Slope', str(patient_data.st_slope), '0-2 scale']
        ]
        
        patient_table = Table(patient_info_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('TOPPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ecf0f1')),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        
        story.append(Paragraph("<b>Patient Information</b>", styles['Heading2']))
        story.append(Spacer(1, 10))
        story.append(patient_table)
        story.append(Spacer(1, 30))
        
        # Health Recommendations
        story.append(Paragraph("<b>Personalized Health Recommendations</b>", styles['Heading2']))
        story.append(Spacer(1, 15))
        
        rec_style = ParagraphStyle(
            'RecStyle',
            parent=styles['Normal'],
            fontSize=11,
            spaceAfter=8,
            leftIndent=20,
            bulletIndent=10
        )
        
        for tip in recommendations:
            story.append(Paragraph(f"• {tip}", rec_style))
        
        story.append(Spacer(1, 30))
        
        # Model Information
        story.append(Paragraph("<b>Model Information</b>", styles['Heading2']))
        story.append(Spacer(1, 10))
        
        model_info_data = [
            ['Model Version', model_meta.get('version', 'Unknown')],
            ['Last Training Date', model_meta.get('last_trained', 'Not available')],
            ['Algorithm', 'Random Forest Classifier'],
            ['Features Used', '11 clinical parameters']
        ]
        
        model_table = Table(model_info_data, colWidths=[2*inch, 3.5*inch])
        model_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#95a5a6')),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        
        story.append(model_table)
        story.append(Spacer(1, 30))
        
        # Footer
        footer_style = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.grey,
            alignment=1
        )
        story.append(Paragraph(
            "This report is generated by an AI-powered screening system. "
            "It is not a substitute for professional medical advice, diagnosis, or treatment.",
            footer_style
        ))
        
        # Build PDF
        doc.build(story)
        
        logger.info(f"PDF report generated successfully: {REPORT_PATH}")
        return REPORT_PATH
    
    except Exception as e:
        logger.error(f"Error generating PDF report: {str(e)}")
        raise
