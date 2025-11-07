# COSC 3337 - Data Science I 
## Classification with uncertainty and Neural Networks

### Due Date: November 9th, 11:59 PM ###

#### Instructions
This assignment has two parts, one for each topic. For the neural networks piece feel free to use either sklearn or Keras.

You wll be provided a GitHub classroom. You are expected to learn how to `push` your code to GitHub, 5 points will be deducted if you submit your assignment outside of GitHub classroom. Please ensure that your Github username, name, and PSID are filled in at the start of the file. Please ensure that all required plots are generated while running your solution and that your interpretations and conclusions, as required for each task.

This homework has been made easier intentionally, there is more stub code provided this time than usual.


#### The goal of this assignment is to:
1. Understand how neural networks, naive bayes and logistic regression methods are usedfor classification tasks.
2. Learn to tune hyperparameters in neural networks avoid overfitting.


#### Part 1: Naive Bayes and Logistic Regression

We will use the `loan.csv` dataset for this section. This dataset is a modified version of an open dataset published by Lending Club, https://huggingface.co/datasets/AnguloM/loan_data. The attributes in the dataset are:

credit.policy: A binary variable indicating whether the customer meets LendingClub.com's credit underwriting criteria (1 for meeting the criteria, 0 otherwise).

purpose: The purpose of the loan, taking values such as "credit_card," "debt_consolidation," "educational," "major_purchase," "small_business," and "all_other."

int.rate: The interest rate of the loan, represented as a proportion (e.g., 0.11 for 11%).

installment: The monthly installment amount owed by the borrower if the loan is funded.

log.annual.inc: The natural log of the self-reported annual income of the borrower.

dti: The debt-to-income ratio of the borrower, calculated as the amount of debt divided by annual income.

fico: The FICO credit score of the borrower.

days.with.cr.line: The number of days the borrower has had a credit line.

revol.bal: The borrower's revolving balance, which represents the amount unpaid at the end of the credit card billing cycle.

revol.util: The borrower's revolving line utilization rate, indicating the amount of the credit line used relative to the total credit available.

inq.last.6mths: The number of inquiries by creditors made on the borrower's credit history in the last 6 months.

delinq.2yrs: The number of times the borrower had been 30+ days past due on a payment in the past 2 years.

pub.rec: The number of derogatory public records, including bankruptcy filings, tax liens, or judgments.

Not.fully.paid: The dependent variable, where "0" indicates that the loan was fully paid by borrowers, and "1" indicates that it was not fully paid.

1. Use one hot encoding to convert the "purpose" attribute into binary (or True/False) attributes. We saw one way to do that in class. You can also consider using Pandas `get_dummies` method. **5 points**

2. Lending Club connected borrowers to people who had money to invest. The investors wanted to know if a person was likely to repay the loan or not. We want to build a classifier to predict the "not.fully.paid" class, to see if we can predict whether a person will repay a loan or not. Use sklearn's GaussianNB or similar method to build a Naive Bayes classifier that uses Gaussian kernels. Don't forget to split data into train and test methods. **5 points**

3. Create a confusion matrix to check the accuracy of your classifier. Analyse the results and give your opinion of whether we have a good classifier or not **3 points**

4. There is code provided in the given notebook that shows how to extract the mean and variance values for each attribute and plot the Gaussian distribution associated with each class. Use it (may need to modify) to plot the Gaussian distributions for 'int.rate' and 'log.annual.inc' features. What do the relative difference in probabilities for a given value of interest rate tell you about which loaners are likely to repay? What does the plot for 'log.annual.inc' tell you? If you were an investor, would you rather invest with a borrower that has a log annual income of 14 or a borrower with log annual income of 9? **5 points**

5. Build a classifier using logistic regression for the same dataset. **4 points**

6. Create a confusion matrix for the logistic regression classifier and analyze the results. **4 points**


#### Part 2: Neural Networks

For this exercise, let us go back to the Wine Quality Dataset. The dataset characterizes specific variety of red wine and provides a range of physiochemical and sensory measurements along with indicators of preceived quality.

**Attributes:**

- **fixed acidity**: based on tartaric acid (g / dm^3)
- **volatile acidity**: based on acetic acid (g / dm^3)
- **citric acid**: based on citric acid (g / dm^3)
- **residual sugar**: based on residual sugar (g / dm^3)
- **chlorides**: based on chlorides (g / dm^3)
- **free sulphur dioxide**: based on SO2 (mg / dm^3)
- **total sulphur dioxide**: based on SO2 (mg / dm^3)
- **density**: based on density (g / cm^3)
- **pH**: based on pH
- **sulphates**: based on potassium sulphate (g / dm^3)
- **alchohol**: based on alcohol (% vol.)
- **quality**: based on sensory data (score between 0 and 10)

This dataset is a (11+1)D dataset.  The quality attribute can be used
to generate a categorical label based on fixed values.  As an example,
- *Class labels for 'wine quality':*
    - Bad: quality < 4
    - Good: 4 < quality <= 7
    - Very Good: quality > 7


1. Write a MLP classifier to predice the quality (bad, good, or very good). Remember to split into test and train datasets. Recall the neural networks prefer attributes be scaled similarly. Either pre-process the data or use a pipeline. Fix the activation function to ReLU. Use cross validation to determine the best number of layers and number of neurons per layers. There are infinitely many combinations possible, try increasing from 1 to 5 layers, and try between 32 to 256 neurons per layer. Each layer can have a different set of neurons. **10 points**

2. Fix the architecture (number of layers and number of neurons) at what you determined was best in step 1. Choose 4 different activation functions and use cross validation to determine the best activation function **10 points**

3. Comment on your strategy in handling the large number of combinations of hyper parameters possible **5 points**

## Deliverables

1. Submit a python script or Jupyter notebook with your code for both parts. Include useful comments. Show your work. Include your analysis/explanations in your script (as comments) or notebook (as text boxes). Boldly state the task name before your explanations.

