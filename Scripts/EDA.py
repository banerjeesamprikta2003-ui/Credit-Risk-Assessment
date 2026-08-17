import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


#Part 1
df = pd.read_excel(r"D:\Project\Credit Risk assessment\Delinquency_prediction_dataset.xlsx")
#print(df)

#dataset information
# print("Dataset Shape : ",df.shape) #prints the no of rows and columns of the data
# print("\nColumn names : ",df.columns) #prints the column names
# print("\nData Types : ",df.dtypes) #prints the data types of each column

#Identify numeric and categorical columns
numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(exclude=np.number).columns
# print("\nNumeric Columns : ",numeric_cols)
# print("\nCategorical Columns : ",categorical_cols)

#Missing values 
missing=pd.DataFrame({
    "Column Name" : df.columns,
    "Missing Values": df.isnull().sum(),
    "Missing Percentage" : (df.isnull().sum()/len(df))*100
}) #prints no of missing values in each column and percentage of missing value counts in each column 
# print("\nMissing Value Summary : ",missing)  

#Summary statistics
# print("\nSummary Statistics : ",df.describe)

#Deliquuent Distribution
# print(df['Delinquent_Account'].value_counts()) #prints no of 0s and no of 1s in the delinquent column
# print(df['Delinquent_Account'].value_counts(normalize=True) * 100) #normalize=True converts counts into proportions and *100 converts proportions into percentages

#Correlation Analysis
correlation_matrix = df[numeric_cols].corr() #selects only numeric columns from the dataframe and calculates the pearson correlation coefficient between every pair of 
#numeric values
target_corr = correlation_matrix['Delinquent_Account'].sort_values(ascending=False)#from the correlation matrix selects only correlation with delinquent account 
#and sorts from highest correlation to lowest correlation
print("\nCorrelation with Delinquent_Account : ",target_corr)

#Average Scores
avg_credit_scores = (
    df.groupby('Delinquent_Account')['Credit_Score'].mean() #groupby splits the dataset into 2 groups and column selected analyses only that column for the 2 groups
)
print(avg_credit_scores)
avg_income = (
    df.groupby('Delinquent_Account')['Income'].mean() #groupby splits the dataset into 2 groups and column selected analyses only that column for the 2 groups
)
print(avg_income)

#Top Predictors
top_predictors = target_corr.drop('Delinquent_Account').head(5) #returns the first five rows and since it is descending order so returns the best 5 predictors
# print("\nTop Predictors of Delinquency : ",top_predictors)

#Employment status categories
# print("\nEmployment Status Categories : ",df['Employment_Status'].value_counts())

#Missed Payments
missed_payment_analysis = (
    df.groupby('Missed_Payments')['Delinquent_Account']
    .mean()
    * 100
)
# print("Delinquency Rate (%) by Missed Payments : ",missed_payment_analysis)
missed_payment_df = missed_payment_analysis.reset_index()

missed_payment_df.columns = [
    'Missed_Payments',
    'Delinquency_Rate_Percent'
]
# print("\nFormatted Table : ",missed_payment_df)
# plt.plot(
#     missed_payment_df['Missed_Payments'],
#     missed_payment_df['Delinquency_Rate_Percent'],
#     marker='o'
# )
# plt.title("Delinquency Rate vs Missed Payments")
# plt.xlabel("Number of Missed Payments")
# plt.ylabel("Delinquency Rate (%)")
# plt.grid(True)
# plt.show()

#Missing percentage for loan andd income
missing_percentage = (
    df[['Income', 'Loan_Balance','Credit_Score']]
    .isnull()
    .mean()
    * 100
)
# print("Missing Value Percentage:")
# print(missing_percentage)

# Identify Credit Utilization Values Above 1.0
over_limit_accounts = df[df['Credit_Utilization'] > 1.0]
# print("Accounts with Credit Utilization > 1.0 : ", over_limit_accounts[['Customer_ID', 'Credit_Utilization']])
# print("\nNumber of over-limit accounts : ", len(over_limit_accounts))
df['over_limit'] = df['Credit_Utilization'] > 1.0
# print("\nOver-limit Indicator:")
# print(df[['Credit_Utilization', 'over_limit']])
df['Credit_Utilization_Capped'] = (
    df['Credit_Utilization']
    .clip(upper=1.0)
)
# print("\nOriginal vs Capped Values:")
# print(
#     df[
#         ['Credit_Utilization',
#          'Credit_Utilization_Capped']
#     ]
# )

#Credit Utilization
# plt.hist(df['Credit_Utilization'].dropna(), bins=20)
# plt.title("Distribution of Credit Utilization")
# plt.xlabel("Credit Utilization")
# plt.ylabel("Frequency")
# plt.show()

#Debt to Income Ratio
# plt.hist(df['Debt_to_Income_Ratio'].dropna(), bins=50)
# plt.title("Distribution of Debt to Income Ratio")
# plt.xlabel("Debt to Income Ratio")
# plt.ylabel("Frequency")
# plt.grid(color='black')
# plt.show()

# Loan Balance
# plt.hist(df['Loan_Balance'].dropna(), bins=20)
# plt.title("Distribution of Loan Balance")
# plt.xlabel("Loan Balance")
# plt.ylabel("Frequency")
# plt.grid(color='black')
# plt.show()

#Part 2
df['Income_missing'] = df['Income'].isnull()
df['Loan_Balance_missing'] = df['Loan_Balance'].isnull()
df['Income'] = (
    df.groupby('Employment_Status')['Income']
    .transform(lambda x: x.fillna(x.median()))
)#groupby segments the data based on employment status, transform preserves the row structure and lambda function states what function
#perform inside each group.

df['Loan_Balance'] = (
    df.groupby('Credit_Card_Type')['Loan_Balance']
    .transform(lambda x: x.fillna(x.median()))
)
df['Credit_Score'].fillna(
    df['Credit_Score'].median(),
    inplace=True
)#inplace tells pandas to update the original object immediately