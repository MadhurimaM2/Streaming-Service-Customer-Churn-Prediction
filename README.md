# 602 Midterm: Streaming Service Customer Churn Prediction

## The Business Problem :
**Can we predict which StreamFlix customers are about to churn, before they actually do?**


If we can identify these customers early enough, the business has a real opportunity to intervene, whether through a targeted discount, a personalized recommendation, or a proactive support outreach, and retain them before it is too late.

The challenge, however, is that churn is rarely loud. Customers do not announce their intention to leave. They simply stop watching, and eventually stop paying. By the time a cancellation appears in a billing report, it is already too late to intervene.

**Dataset Overview**

The dataset contains customer-level subscription and behavioral data for StreamFlix users, with 37 original features covering user activity and engagement across 10,000 records. The target variable is will_churn (0 = retained, 1 = churned), with a churn rate of 18.89%. The dataset also contains approximately 2,500 missing values across various columns, which are handled.

**Class Imbalance**

<img src="viz1_churn_distribution.png" width="500"/>

The dataset is heavily imbalanced; 81% of customers did not churn, and only 19% did. A model that simply predicts "no churn" for every customer would hit 81% accuracy while catching zero actual churners. That makes accuracy a completely meaningless metric for this problem, and we drop it entirely. Instead, we evaluate on Recall, F1-Score, and ROC-AUC, metrics that actually reflect how well the model identifies churners. To prevent the model from learning to ignore the minority class during training, we apply **SMOTE** to rebalance the class distribution strictly within each training fold.

### Exploratory Data Analysis

### Churn Distribution
The first thing we examined was the distribution of our target variable. 

<table>
  <tr>
    <td><img src="viz2_churn_by_plan.png" width="300"/></td>
    <td><img src="viz3_churn_by_billing.png" width="300"/></td>
    <td><img src="viz5_days_since_watch.png" width="300"/></td>
  </tr>
</table>

### Churn Rate by Subscription Plan
We next examined whether churn rates differed meaningfully across subscription tiers. The bar chart plots the churn rate for each plan type, with a red dashed line marking the overall average churn rate as a baseline reference.  

### Churn Rate by Billing Cycle
We then compared churn rates between monthly and annual billing customers. Customers who commit to an annual plan have made a stronger financial and psychological investment in the platform, and they are less likely to churn mid-cycle, stating that the billing cycle is a meaningful predictor worth including in our model.

### Average Days Since Last Watch vs. Churn
Customers who churned had significantly more days since their last watch session. A customer who has not logged in for over a week is already showing disengagement, and this behavioral drift is often a precursor to cancellation. This finding directly motivated our 'inactive_user_flag' feature.

### Feature Engineering

 12 new features have been added, all grounded directly in what the EDA revealed, bringing the dataset from 37 to 49 columns.

Customer lifecycle stage — tenure-based features that capture where a customer sits in their journey. Early-lifecycle subscribers are disproportionately at risk before they form a platform habit, so rather than relying on raw tenure days alone, we bucket customers into loyalty tiers — New, Mid, and Loyal — to let the model learn this non-linearity more cleanly.

Engagement depth — composite and derived features that measure how broadly and consistently a customer interacts with the platform. A single session count tells you very little; the aggregate of sessions, unique titles watched, content variety, watchlist activity, and ratings given gives a far richer picture of genuine platform attachment. We also derive a binary flag that cleanly splits customers above and below the median engagement threshold — active versus passive.

Inactivity signals — both binary and continuous features that flag behavioral drift. A customer going quiet is often the earliest observable sign that a cancellation is coming, and we capture this at two levels: a hard threshold flag for customers who haven't watched in over 7 days, and a continuous gap metric that tracks average time between sessions.

Account health is a feature that consolidates billing friction and supports activity into clean, actionable risk signals. Payment failures and account holds are combined into a single score, and any customer with an open support ticket is flagged separately. Financial and service friction are two of the most direct and operationally actionable churn drivers in this dataset.

### Modelling Approach

To predict customer churn within the next 30 days, several supervised machine learning models were evaluated. Since the dataset is not balanced, SMOTE (Synthetic Minority Oversampling Technique) was applied on the training dataset to create artificial churn customers and balance the overall training dataset.

### Models Evaluated

Logistic Regression, Random Forest, XGBoost

Evaluation was performed using **cross-validation**.

**Model Performance Comparison**

| Model / Metrics        | **ROC-AUC** | **Precision** | **Recall** | **F1** **Score** |
| ---------------------- | ----------- | ------------- | ---------- | ---------------- |
| **LogisticRegression** | 0.7028      | 0.3495        | **0.4554** | **0.3953**       |
| **RandomForest**       | **0.7382**  | **0.4994**    | 0.0582     | 0.1039           |
| **XGBoost**            | 0.7262      | 0.4493        | 0.2019     | 0.2784           |

Although Random Forest achieved the highest ROC-AUC, it detected very few churners. Since it is important for our model to correctly identify as many churn customers as possible, it means **Recall is the value our model should focus to improve**. Hence, in this case, out of all the three models, **Logistic Regression is the best performing model**.

### Hyperparameter Tuning

This is done to improve the ROC-AUC of our model, which comes to be 0.702. After tuning, the optimal C (regularization strength) was found to be **0.00215**. This improved the ROC-AUC to **0.737**, making the model more reliable for churn prediction.

### Threshold Optimization

By default, models classify churn when probability > 0.5.

However, in churn prediction it is more important to **identify as many churners as possible**. Our model recall is around 0.45. So, to improve that, we tweaked the threshold.

| **Threshold** | **Precision** | **Recall**   |
| ------------- | ------------- | ------------ |
| 0.1           | 0.189759      | 1.000000     |
| 0.2           | 0.199244      | 0.976190     |
| **0.3**       | **0.233903**  | **0.941799** |
| 0.4           | 0.270514      | 0.793651     |
| 0.5           | 0.327935      | 0.642857     |

![Threshold](Images/Threshold.png)

From the above result, we see that the recall increases significantly with lower thresholds. While thresholds 0.1 and 0.2 give very high recalls, they lower the precision significantly, thus increasing false positives, which would not be practical for the business. At 0.4 and 0.5 the recall has a significant drop. Hence, it would be best to **choose the threshold to be 0.3, which will result in the model catching significant amount of churn customers, while keeping precision manageable.**

### Model Performance

![Classification_Report](Images/Model_performance.png)

Now with the adjusted threshold of 0.3, we can see our model captures 94% of the churn customers, enabling the business to intervene early. While some non-churn customers are also flagged, this tradeoff is acceptable because the cost of losing a customer is likely higher than the cost of offering retention incentives.

### Confusion Matrix

|                 | Predicted No Churn | Predicted Churn |
| --------------- | ------------------ | --------------- |
| Actual No Churn | 456                | 1166            |
| Actual Churn    | 22                 | 356             |

The model correctly identifies **356 out of 378 churners**, missing only **22 customers**. This high recall ensures that the majority of at-risk customers can be targeted for retention campaigns.

However, as we can see, the number of false positives is pretty high (1166). Hence, to reduce wastage of business resources, we have divided the customers in different risk segments, so that the business can target high risk customers as a priority and efficiently allocate its resources.

### Customer Risk Segmentation

Using predicted churn probabilities, customers were segmented into three risk groups.

| Churn Risk Segment | Count    | Mean         | Percentage |
| ------------------ | -------- | ------------ | ---------- |
| Low Risk           | 2458     | 0.219649     | 24.58      |
| Medium Risk        | 5383     | 0.439559     | 53.83      |
| **High Risk**      | **2159** | **0.721968** | **21.59**  |

**Interpretation**

Approximately **22% of customers fall into the high-risk category** (average 72% risk). These customers should be prioritized for proactive retention interventions such as targeted offers and personalized recommendations. The business can focus on these 22% customers first, instead of the entire user base, thus efficiently handling the marketing cost.

### Key Drivers of Churn

Feature importance analysis revealed the most influential factors affecting churn risk.

![Feature_Importance](Images/Feature_Importance.png)

**Top Churn Risk Indicators**

- Account on hold
- Inactive users
- Long time since last watch
- New customers

**Features Associated With Retention**

- High content completion rate
- Binge watchers
- Higher engagement levels
- Longer subscription tenure
- Annual billing plans

### Conclusion

We developed a predictive model to identify StreamFlix customers at a risk of churning in the next 30 days. Our final model successfully detects the majority of potential churners by leveraging behavioral, engagement, and subscription features. Our key findings highlight that **customer inactivity, low engagement, and payment-related issues** are strong indicators of churn risk. By proactively identifying customers belonging to the 'high-risk segment', StreamFlix can implement targeted retention strategies to reduce churn and improve long-term customer value.

### Business Recommendations

Based on the model insights, the following actions are recommended:

**1\. Early Engagement Campaigns**

Customers with low engagement should receive:

- personalized recommendations
- curated playlists

**2\. Inactivity Alerts**

Users inactive for more than 7 days should receive:

- email reminders
- "continue watching" notifications

**3\. Billing Support**

Customers with payment failures should be contacted with:

- payment reminders
- alternative payment options

### Recommendations Prioritizing Risk Segments

**Low-Risk Customers**

- Maintain engagement through regular updates and new content notifications

**Medium-Risk Customers**

- Increase engagement through content recommendations
- Encourage watchlist usage

**High-Risk Customers**

- Offer targeted discounts
- Provide personalized recommendations
- Initiate proactive customer support

### Model Deployment

The final trained model has been saved for reuse in production systems. This will allow StreamFlix to periodically evaluate new customer data and automatically flag users who are likely to churn within the next 30 days, without retraining the entire model.