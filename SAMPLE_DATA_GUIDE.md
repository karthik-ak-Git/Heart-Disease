# 📋 Sample Data Feature Guide

## Overview
Both the web application and Jupyter notebook now include a convenient "Load Sample Data" button for quick testing and demonstrations.

---

## 🌐 Web Application

### How to Use:
1. Start the server:
   ```bash
   uvicorn app.main:app --reload
   ```

2. Open browser: `http://localhost:8000`

3. Click the **"📋 Load Sample Data"** button (green button next to Predict)

4. All form fields will be automatically populated with sample patient data

5. Click **"Predict Heart Disease Risk"** to get instant results

### Features:
- ✨ **Smooth Animations** - Fields highlight in green when populated
- ✅ **Success Message** - Confirmation that data loaded successfully
- 🎯 **Auto-scroll** - Automatically scrolls to the form
- ⚡ **One-Click Test** - Perfect for demos and testing

---

## 📓 Jupyter Notebook

### How to Use:
1. Open the notebook:
   ```bash
   jupyter notebook PROJECT_CODE_NOTEBOOK.ipynb
   ```

2. Run the **first cell** (Quick Start section) to see the Load Sample Data button

3. Click **"📋 Load Sample Data"** to display sample patient information

4. Run the **second cell** to get the prediction button

5. Click **"🔮 Predict with Sample Data"** to make a prediction

### Features:
- 🎨 **Interactive Buttons** - Beautiful ipywidgets buttons
- 📊 **Formatted Output** - Well-structured patient data display
- 🔮 **Instant Predictions** - Test predictions without writing code
- 💡 **Health Recommendations** - Automatic health advice based on results

---

## 👤 Sample Patient Profile

The sample data represents a **45-year-old male** with moderate risk factors:

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Age** | 45 | Middle-aged adult |
| **Sex** | 1 (Male) | Gender |
| **Chest Pain Type** | 2 | Atypical angina |
| **Resting BP** | 130 mm Hg | Slightly elevated |
| **Cholesterol** | 250 mg/dl | Borderline high |
| **Fasting Blood Sugar** | 0 (No) | Normal (<120 mg/dl) |
| **Resting ECG** | 1 | ST-T wave abnormality |
| **Max Heart Rate** | 150 bpm | Moderate exercise capacity |
| **Exercise Angina** | 0 (No) | No exercise-induced pain |
| **Oldpeak** | 2.3 | ST depression |
| **ST Slope** | 1 | Flat slope |

### Expected Result:
- **Risk Level:** Varies based on model (typically moderate risk)
- **Use Case:** Ideal for demonstrations and testing all features
- **Realistic:** Based on typical clinical scenarios

---

## 🎯 Use Cases

### 1. **Quick Testing**
- Verify application is working correctly
- Test after making code changes
- Validate model predictions

### 2. **Demonstrations**
- Show application to stakeholders
- Live presentations
- Client demos

### 3. **Development**
- Test UI/UX improvements
- Validate form validation
- Debug prediction pipeline

### 4. **Training**
- Teach new team members
- Onboard users
- Create tutorials

---

## 🔧 Customization

### Web Application
Edit the `loadSampleData()` function in `app/templates/index.html`:

```javascript
const sampleData = {
    age: 45,              // Change values here
    sex: 1,
    chest_pain_type: 2,
    // ... modify as needed
};
```

### Jupyter Notebook
Edit the `sample_patient_data` dictionary in cell 2 of `PROJECT_CODE_NOTEBOOK.ipynb`:

```python
sample_patient_data = {
    "age": 45,          # Modify values here
    "sex": 1,
    "cp": 2,
    # ... customize as needed
}
```

---

## 💡 Tips

1. **Multiple Profiles:** You can create multiple sample profiles by duplicating the load button with different data

2. **Validation Testing:** Try modifying values to test validation (e.g., age < 18, BP > 200)

3. **Comparison:** Load sample data, get prediction, then modify one parameter to see impact

4. **Education:** Use sample data to explain how different factors affect heart disease risk

---

## 🚀 Next Steps

After testing with sample data:
1. Try creating your own test cases
2. Modify parameters to see how predictions change
3. Compare results with different patient profiles
4. Generate PDF reports with sample data
5. Test the feedback and retraining features

---

## 📞 Need Help?

- **Documentation:** See README.md for full setup guide
- **API Docs:** Visit http://localhost:8000/docs for API reference
- **Presentation:** See PRESENTATION.md for project overview

---

*Happy Testing! 🎉*
