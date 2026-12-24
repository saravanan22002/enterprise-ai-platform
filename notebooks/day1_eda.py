#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project directory
BASE_DIR = Path.cwd().parent

# Dataset paths
DATA_DIR = BASE_DIR / "data" / "processed"
CHART_DIR = BASE_DIR / "outputs" / "charts"
REPORT_DIR = BASE_DIR / "reports"

print("Enterprise AI Customer Intelligence Platform")
print("=" * 50)

print("Data directory:", DATA_DIR)
print("Charts directory:", CHART_DIR)
print("Reports directory:", REPORT_DIR)

print("\nNotebook setup completed!")


# In[3]:


# Load cleaned datasets

customers = pd.read_csv(DATA_DIR / "customers_clean.csv")
sales = pd.read_csv(DATA_DIR / "sales_clean.csv", parse_dates=["date"])
tickets = pd.read_csv(DATA_DIR / "tickets_clean.csv")
enriched_customers = pd.read_csv(DATA_DIR / "customers_enriched.csv")

print("CUSTOMERS")
display(customers.head())

print("SALES")
display(sales.head())

print("SUPPORT TICKETS")
display(tickets.head())

print("ENRICHED CUSTOMERS")
display(enriched_customers.head())


# In[4]:


# Customer Analysis

print("CUSTOMER ANALYSIS")
print("=" * 40)

print("Total customers:", len(customers))
print("Average customer age:", customers["age"].mean())
print("Average annual income:", customers["annual_income"].mean())

print("\nSALES ANALYSIS")
print("=" * 40)

print("Total sales:", len(sales))
print("Total revenue:", sales["amount"].sum())
print("Average sale:", sales["amount"].mean())
print("Highest sale:", sales["amount"].max())
print("Lowest sale:", sales["amount"].min())

print("\nREVENUE BY CUSTOMER")

revenue = sales.groupby("customer_id")["amount"].sum()
display(revenue.reset_index())


# In[5]:


# Monthly Sales Analysis

print("MONTHLY SALES ANALYSIS")
print("=" * 40)

sales["month"] = sales["date"].dt.to_period("M").astype(str)

monthly_sales = (
    sales.groupby("month")["amount"]
    .sum()
    .reset_index()
)

display(monthly_sales)

# Support Ticket Analysis

print("\nSUPPORT TICKET ANALYSIS")
print("=" * 40)

print("Total tickets:", len(tickets))

ticket_summary = (
    tickets.groupby("category")
    .size()
    .reset_index(name="ticket_count")
)

display(ticket_summary)

print("\nTickets by priority:")
display(tickets.groupby("priority").size().reset_index(name="count"))


# In[6]:


# 1. Monthly Revenue - Line Chart
plt.figure(figsize=(8, 5))
plt.plot(monthly_sales["month"], monthly_sales["amount"], marker="o")
plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid(True)
plt.show()


# 2. Revenue by Customer - Bar Chart
plt.figure(figsize=(8, 5))
revenue.plot(kind="bar")
plt.title("Revenue by Customer")
plt.xlabel("Customer ID")
plt.ylabel("Revenue")
plt.show()


# 3. Sales Amount - Histogram
plt.figure(figsize=(8, 5))
plt.hist(sales["amount"], bins=5, edgecolor="black")
plt.title("Sales Amount Distribution")
plt.xlabel("Sale Amount")
plt.ylabel("Frequency")
plt.show()


# 4. Customer Age vs Annual Income - Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(customers["age"], customers["annual_income"])
plt.title("Customer Age vs Annual Income")
plt.xlabel("Age")
plt.ylabel("Annual Income")
plt.show()


# 5. Support Tickets - Bar Chart
plt.figure(figsize=(8, 5))
plt.bar(ticket_summary["category"], ticket_summary["ticket_count"])
plt.title("Support Tickets by Category")
plt.xlabel("Category")
plt.ylabel("Number of Tickets")
plt.show()


# In[7]:


# Final Exploratory Data Analysis Summary

print("ENTERPRISE AI CUSTOMER INTELLIGENCE PLATFORM")
print("EXPLORATORY DATA ANALYSIS SUMMARY")
print("=" * 50)

print("Total Customers:", len(customers))
print("Total Sales Records:", len(sales))
print("Total Support Tickets:", len(tickets))
print("Total Revenue:", sales["amount"].sum())
print("Average Sale:", round(sales["amount"].mean(), 2))

print("\nKEY FINDINGS")
print("1. Total revenue is 101000.")
print("2. January has the highest monthly revenue.")
print("3. Customer ID 1 has the highest recorded revenue.")
print("4. Billing and Technical have the most support tickets.")
print("5. Two support tickets have High priority.")

print("\nEDA COMPLETED SUCCESSFULLY!")


# In[ ]:




