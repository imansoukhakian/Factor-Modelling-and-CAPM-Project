import pandas as pd
import numpy as np  
import matplotlib as plt
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Part 1: Hedge Fund
df1 = pd.read_excel(r"C:\Users\imans\OneDrive\\Desktop\Frankfurt\Portfolio Management\First Project\HW1_Hedge Fund.xlsx")  # contains Jan-05 format
df2 = pd.read_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Portfolio Management\First Project\HW1_Factors.xlsx")  # contains 192701 format
df3 = pd.read_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Portfolio Management\First Project\HW1_Unknown.xlsx")  # contains 192701 format
df4 = pd.read_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Portfolio Management\First Project\HW1_World.xlsx")  # contains 192701 format

df2['Date'] = pd.to_datetime(df2['Date'].astype(str), format='%Y%m')
df3['Date'] = pd.to_datetime(df3['Date'].astype(str), format='%Y%m')
df4['Date'] = pd.to_datetime(df4['Date'].astype(str), format='%Y%m')

Merged_File = pd.merge(df1, df2, on="Date", how="left")
Merged_File = Merged_File.dropna()
Merged_File[["Mkt-RF", "SMB", "HML", "Mom","RF"]] = Merged_File[["Mkt-RF", "SMB", "HML", "Mom","RF"]] / 100
Merged_File[["Aggregate Index", "Long/Short", "Market Neutral", "Growth","Value", "Event-Driven", "Macro", "FI Arbitrage"]] = Merged_File[["Aggregate Index", "Long/Short", "Market Neutral", "Growth","Value", "Event-Driven", "Macro", "FI Arbitrage"]].sub(Merged_File["RF"], axis=0)

# CAPM
#1 CAPM: Aggregate Index
Y1 = Merged_File["Aggregate Index"]
X = Merged_File["Mkt-RF"]
X = sm.add_constant(X)
model_1 = sm.OLS(Y1, X).fit()
#print(model_1.summary())

#2 CAPM: Long/Short
Y2 = Merged_File["Long/Short"]
model_2 = sm.OLS(Y2, X).fit()
#print(model_2.summary())

#3 CAPM: Market Neutral
Y3 = Merged_File["Market Neutral"]
model_3 = sm.OLS(Y3, X).fit()
#print(model_3.summary())

#4 CAPM: Growth
Y4 = Merged_File["Growth"]
model_4 = sm.OLS(Y4, X).fit()
#print(model_4.summary())

#5 CAPM: Value
Y5 = Merged_File["Value"]
model_5 = sm.OLS(Y5, X).fit()
#print(model_5.summary())

#6 CAPM: Event-Driven
Y6 = Merged_File["Event-Driven"]
model_6 = sm.OLS(Y6, X).fit()
#print(model_6.summary())

#7 CAPM: Macro
Y7 = Merged_File["Macro"]
model_7 = sm.OLS(Y7, X).fit()
#print(model_7.summary())

#8 CAPM: FI Arbitrage
Y8 = Merged_File["FI Arbitrage"]
model_8 = sm.OLS(Y8, X).fit()
#print(model_8.summary())

# Scatter Plot
ys = [Y1, Y2, Y3, Y4, Y5, Y6, Y7, Y8]
labels = ["Aggregate Index", "Long/Short", "Market Neutral", "Growth",
          "Value", "Event-Driven", "Macro", "FI Arbitrage"]

#for y, lab in zip(ys, labels):
    #plt.scatter(Merged_File["Mkt-RF"], y, alpha=0.7)
    #plt.xlabel("Market Excess Return")
    #plt.ylabel(lab)
    #plt.title(f"{lab} vs Market Excess Return")
    #plt.show()


# Four Factor Models
#1 Four Factor Model: Aggregate Index
X2 = Merged_File[["Mkt-RF","SMB","HML","Mom"]]
X2 = sm.add_constant(X2)
model_9 = sm.OLS(Y1, X2).fit()
#print(model_9.summary())
fitted_1 = model_9.fittedvalues   
actual_1 = Y1                     
#plt.scatter(fitted_1, actual_1, alpha=0.7)
#plt.plot([actual_1.min(), actual_1.max()],[actual_1.min(), actual_1.max()],color="red", linestyle="--", linewidth=1.5)  
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Aggregate Index)")
#plt.show()

#2 Four Factor Model: Long/Short
model_10 = sm.OLS(Y2, X2).fit()
#print(model_10.summary())
fitted_2 = model_10.fittedvalues   
actual_2 = Y2                     
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_2, actual_2, alpha=0.7)
#plt.plot([actual_2.min(), actual_2.max()],[actual_2.min(), actual_2.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Long/Short)")
#plt.show()

#3 Four Factor Model: Market Neutral
model_11 = sm.OLS(Y3, X2).fit()
#print(model_11.summary())
fitted_3 = model_11.fittedvalues   
actual_3 = Y3                     
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_3, actual_3, alpha=0.7)
#plt.plot([actual_3.min(), actual_3.max()],[actual_3.min(), actual_3.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Market Neutral)")
#plt.show()

#4 Four Factor Model: Growth
model_12 = sm.OLS(Y4, X2).fit()
#print(model_12.summary())
fitted_4 = model_12.fittedvalues   
actual_4 = Y4                     
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_4, actual_4, alpha=0.7)
#plt.plot([actual_4.min(), actual_4.max()],[actual_4.min(), actual_4.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Growth)")
#plt.show()

#5 Four Factor Model: Value
model_13 = sm.OLS(Y5, X2).fit()
#print(model_13.summary())
fitted_5 = model_13.fittedvalues   
actual_5 = Y5                     
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_5, actual_5, alpha=0.7)
#plt.plot([actual_5.min(), actual_5.max()],[actual_5.min(), actual_5.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Value)")
#plt.show()

#6 Four Factor Model: Event-Driven
model_14 = sm.OLS(Y6, X2).fit()
#print(model_14.summary())
fitted_6 = model_14.fittedvalues   
actual_6 = Y6                     
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_6, actual_6, alpha=0.7)
#plt.plot([actual_6.min(), actual_6.max()],[actual_6.min(), actual_6.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Event-Driven)")
#plt.show()

#7 Four Factor Model: Macro
model_15 = sm.OLS(Y7, X2).fit()
#print(model_15.summary())
fitted_7 = model_15.fittedvalues   
actual_7 = Y7                    
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_7, actual_7, alpha=0.7)
#plt.plot([actual_7.min(), actual_7.max()],[actual_7.min(), actual_7.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (Macro)")
#plt.show()

#8 Four Factor Model: FI Arbitrage
model_16 = sm.OLS(Y8, X2).fit()
#print(model_16.summary())
fitted_8 = model_16.fittedvalues   
actual_8 = Y8                    
#plt.figure(figsize=(6,6))
#plt.scatter(fitted_8, actual_8, alpha=0.7)
#plt.plot([actual_8.min(), actual_8.max()],[actual_8.min(), actual_8.max()],color="red", linestyle="--", linewidth=1.5) 
#plt.xlabel("Fitted Values (Predicted)")
#plt.ylabel("Actual Values")
#plt.title("Actual vs Fitted (FI Arbitrage)")
#plt.show()

# Time Varying Beta
#1 CAPM: Aggregate Index
Merged_File["MarketState"] = np.where(Merged_File["Mkt-RF"] >= 0, "Up", "Down")
# Up markets
df_up = Merged_File[Merged_File["MarketState"] == "Up"]
X_up = sm.add_constant(df_up["Mkt-RF"])
model_up_1 = sm.OLS(df_up["Aggregate Index"], X_up).fit()

# Down markets
df_down = Merged_File[Merged_File["MarketState"] == "Down"]
X_down = sm.add_constant(df_down["Mkt-RF"])
model_down_1 = sm.OLS(df_down["Aggregate Index"], X_down).fit()
#print(model_up_1.summary())
#print(model_down_1.summary())


#2 CAPM: Long/Short
# Up markets
model_up_2 = sm.OLS(df_up["Long/Short"], X_up).fit()

# Down markets
model_down_2 = sm.OLS(df_down["Long/Short"], X_down).fit()
#print(model_up_2.summary())
#print(model_down_2.summary())

#3 CAPM: Market Neutral
# Up markets
model_up_3 = sm.OLS(df_up["Market Neutral"], X_up).fit()

# Down markets
model_down_3 = sm.OLS(df_down["Market Neutral"], X_down).fit()
#print(model_up_3.summary())
#print(model_down_3.summary())

#4 CAPM: Growth
# Up markets
model_up_4 = sm.OLS(df_up["Growth"], X_up).fit()

# Down markets
model_down_4 = sm.OLS(df_down["Growth"], X_down).fit()
#print(model_up_4.summary())
#print(model_down_4.summary())

#5 CAPM: Value
# Up markets
model_up_5 = sm.OLS(df_up["Value"], X_up).fit()

# Down markets
model_down_5 = sm.OLS(df_down["Value"], X_down).fit()
#print(model_up_5.summary())
#print(model_down_5.summary())

#6 CAPM: Event-Driven
# Up markets
model_up_6 = sm.OLS(df_up["Event-Driven"], X_up).fit()

# Down markets
model_down_6 = sm.OLS(df_down["Event-Driven"], X_down).fit()
#print(model_up_6.summary())
#print(model_down_6.summary())

#7 CAPM: Macro
# Up markets
model_up_7 = sm.OLS(df_up["Macro"], X_up).fit()

# Down markets
model_down_7 = sm.OLS(df_down["Macro"], X_down).fit()
#print(model_up_7.summary())
#print(model_down_7.summary())

#8 CAPM: FI Arbitrage
# Up markets
model_up_8 = sm.OLS(df_up["FI Arbitrage"], X_up).fit()

# Down markets
model_down_8 = sm.OLS(df_down["FI Arbitrage"], X_down).fit()
#print(model_up_8.summary())
#print(model_down_8.summary())

# Autocorrelation
Merged_File["Aggregate_Index_Lagged"] = Merged_File["Aggregate Index"].shift(1)
Merged_File["Long/Short_Lagged"] = Merged_File["Long/Short"].shift(1)
Merged_File["Market Neutral_Lagged"] = Merged_File["Market Neutral"].shift(1)
Merged_File["Growth_Lagged"] = Merged_File["Growth"].shift(1)
Merged_File["Value_Lagged"] = Merged_File["Value"].shift(1)
Merged_File["Event-Driven_Lagged"] = Merged_File["Event-Driven"].shift(1)
Merged_File["Macro_Lagged"] = Merged_File["Macro"].shift(1)
Merged_File["FI Arbitrage_Lagged"] = Merged_File["FI Arbitrage"].shift(1)
Merged_File = Merged_File.dropna()

# Aggregate Index
AR_Y_1 = Merged_File["Aggregate Index"]
AR_X_1 = sm.add_constant(Merged_File["Aggregate_Index_Lagged"])
AR_1 = sm.OLS(AR_Y_1, AR_X_1).fit()
#print(AR_1.summary())

# Long/Short
AR_Y_2 = Merged_File["Long/Short"]
AR_X_2 = sm.add_constant(Merged_File["Long/Short_Lagged"])
AR_2 = sm.OLS(AR_Y_2, AR_X_2).fit()
#print(AR_2.summary())

# Market Neutral
AR_Y_3 = Merged_File["Market Neutral"]
AR_X_3 = sm.add_constant(Merged_File["Market Neutral_Lagged"])
AR_3 = sm.OLS(AR_Y_3, AR_X_3).fit()
#print(AR_3.summary())

# Growth
AR_Y_4 = Merged_File["Growth"]
AR_X_4 = sm.add_constant(Merged_File["Growth_Lagged"])
AR_4 = sm.OLS(AR_Y_4, AR_X_4).fit()
#print(AR_4.summary())

# Value
AR_Y_5 = Merged_File["Value"]
AR_X_5 = sm.add_constant(Merged_File["Value_Lagged"])
AR_5 = sm.OLS(AR_Y_5, AR_X_5).fit()
#print(AR_5.summary())

# Event-Driven
AR_Y_6 = Merged_File["Event-Driven"]
AR_X_6 = sm.add_constant(Merged_File["Event-Driven_Lagged"])
AR_6 = sm.OLS(AR_Y_6, AR_X_6).fit()
#print(AR_6.summary())

# Macro
AR_Y_7 = Merged_File["Macro"]
AR_X_7 = sm.add_constant(Merged_File["Macro_Lagged"])
AR_7 = sm.OLS(AR_Y_7, AR_X_7).fit()
#print(AR_7.summary())

# FI Arbitrage
AR_Y_8 = Merged_File["FI Arbitrage"]
AR_X_8 = sm.add_constant(Merged_File["FI Arbitrage_Lagged"])
AR_8 = sm.OLS(AR_Y_8, AR_X_8).fit()
#print(AR_8.summary())

# Part 2: Mutual Fund
Merged_File_2 = pd.merge(df3, df2, on="Date", how="left")
Merged_File_2 = Merged_File_2.dropna()
Merged_File_2[["Mkt-RF", "SMB", "HML", "Mom","RF"]] = Merged_File_2[["Mkt-RF", "SMB", "HML", "Mom","RF"]] / 100
Merged_File_2[["One","Two","Three","Four"]] = Merged_File_2[["One","Two","Three","Four"]].sub(Merged_File_2["RF"], axis=0)
One_return=Merged_File_2["One"]
Two_return=Merged_File_2["Two"]
Three_return=Merged_File_2["Three"]
Four_return=Merged_File_2["Four"]
Independend_Variables = Merged_File_2[["Mkt-RF","SMB","HML","Mom"]]
Independend_Variables = sm.add_constant(Independend_Variables)
model_Mutual_One = sm.OLS(One_return, Independend_Variables).fit()
model_Mutual_Two = sm.OLS(Two_return, Independend_Variables).fit()
model_Mutual_Three = sm.OLS(Three_return, Independend_Variables).fit()
model_Mutual_Four = sm.OLS(Four_return, Independend_Variables).fit()
#print(model_Mutual_One.summary())
#print(model_Mutual_Two.summary())
#print(model_Mutual_Three.summary())
#print(model_Mutual_Four.summary())


# Part 3: International Momentum
Merged_File_3 = pd.merge(df4, df2, on="Date", how="left")
Merged_File_3 = Merged_File_3.dropna()
Merged_File_3[["Mkt-RF", "SMB", "HML", "Mom","RF","Austria","Australia","Belgium","Canada","Denmark","Finland","France","Germany","HongKong","Ireland","Italy","Japan","Netherlands","New Zealand","Norway","Singapore","Spain","Sweden","Switzerland","UK"]] = Merged_File_3[["Mkt-RF", "SMB", "HML", "Mom","RF","Austria","Australia","Belgium","Canada","Denmark","Finland","France","Germany","HongKong","Ireland","Italy","Japan","Netherlands","New Zealand","Norway","Singapore","Spain","Sweden","Switzerland","UK"]] / 100
Merged_File_3 = Merged_File_3.drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")
Country_columns=["Austria","Australia","Belgium","Canada","Denmark","Finland","France","Germany","HongKong","Ireland","Italy","Japan","Netherlands","New Zealand","Norway","Singapore","Spain","Sweden","Switzerland","UK"]
Country_data=Merged_File_3[Country_columns].astype(float)
Cummulative_return_calculation = (np.log1p(Country_data).shift(2).rolling(11).sum().pipe(np.expm1)) 
Merged_File_3 = Merged_File_3.join(Cummulative_return_calculation.add_suffix("_Cummulative"))
Merged_File_3 = Merged_File_3.dropna()

Cummulative_columns = [c + "_Cummulative" for c in Country_columns]
Cummulative_for_rank = Merged_File_3[Cummulative_columns].rename(columns=dict(zip(Cummulative_columns, Country_columns)))

ranks = Cummulative_for_rank.rank(axis=1, ascending=False, method="first")
TOP_Countries, BOT_Countries = 4, 4
n = len(Country_columns)           
MID_Countries = n - TOP_Countries - BOT_Countries       

top_mapping = ranks.le(TOP_Countries)
bot_mapping = ranks.ge(n - BOT_Countries + 1)
mid_mapping = ranks.notna() & ~top_mapping & ~bot_mapping

Weight_top = 0.50 / TOP_Countries             
Weight_mid = 0.50 / MID_Countries             

Weights = pd.DataFrame(0.0, index=Merged_File_3.index, columns=Country_columns)
Weights[top_mapping] = Weight_top
Weights[mid_mapping] = Weight_mid

Merged_File_3["Momentum_Portfolio"] = (Weights * Merged_File_3[Country_columns]).sum(axis=1)
Merged_File_3["Momentum_Excess_Return"] = Merged_File_3["Momentum_Portfolio"] - Merged_File_3["RF"]

Annualized_Mean_Return=(Merged_File_3["Momentum_Portfolio"].mean()+1)**12-1
Annualized_Mean_Excess_Return=(Merged_File_3["Momentum_Excess_Return"].mean()+1)**12-1
Annualized_Volatility=Merged_File_3["Momentum_Portfolio"].std(ddof=1)*np.sqrt(12)
Annualized_Sharp_ratio=Annualized_Mean_Excess_Return/Annualized_Volatility
print(Annualized_Mean_Return)
print(Annualized_Mean_Excess_Return)
print(Annualized_Volatility)
print(Annualized_Sharp_ratio)

#plt.figure()
Merged_File_3["Momentum_Portfolio"].dropna().hist(bins=30)
#plt.title("Momentum Portfolio — Monthly Return Distribution")
#plt.xlabel("Monthly Return")
#plt.ylabel("Frequency")
#plt.tight_layout()
#plt.show()

Y_Third_Assighnment = Merged_File_3["Momentum_Excess_Return"]
X_Third_Assignment = sm.add_constant(Merged_File_3[["Mkt-RF","SMB","HML","Mom"]]) 

Model_Third_Assignment = sm.OLS(Y_Third_Assighnment, X_Third_Assignment).fit()
#print(Model_Third_Assignment.summary())

# Part 4: Global Equity
Merged_File_4 = pd.merge(df1, df4, on="Date", how="left")
Merged_File_4 = Merged_File_4.dropna()
HF_Columns_Task4=["Aggregate Index", "Long/Short", "Market Neutral","Growth", "Value", "Event-Driven", "Macro", "FI Arbitrage"]
Country_Columns_Task4=["Austria","Australia","Belgium","Canada","Denmark","Finland","France","Germany","HongKong","Ireland","Italy","Japan","Netherlands","New Zealand","Norway","Singapore","Spain","Sweden","Switzerland","UK"]
Task_4_Results = []

for HF in HF_Columns_Task4:              
    for C in Country_Columns_Task4:         
        Regression_Task4 = Merged_File_4[[HF, C]].dropna()  
        Y = Merged_File_4[HF]
        X = sm.add_constant(Merged_File_4[C])          
        Model_Fourth_Assignment = sm.OLS(Y, X).fit()
        R2 = Model_Fourth_Assignment.rsquared                     
        Task_4_Results.append({"HedgeFund": HF, "Country": C, "R2": R2})

Results = pd.DataFrame(Task_4_Results)
Pivot_R2 = Results.pivot(index="Country", columns="HedgeFund", values="R2")
Pivot_R2 = Pivot_R2.round(2) 
Pivot_R2.to_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Portfolio Management\First Project\Task4_R2_Pivot.xlsx")

#print(Pivot_R2)
