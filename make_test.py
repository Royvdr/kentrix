import pandas as pd

# Let's create a dirty spreadsheet to prove the auto-mapper works
test_data = {
    "Vehicle_Stock_Number": [5001, 5002, 5003],
    "License_Plate_Number": ["PP-431-Z", "T-942-LP", "T-132-RV"], # Mixed formats
    "Dealer_Notes": ["Check brakes", "Clean interior", "Exotic spec"]
}

df = pd.DataFrame(test_data)
# Save it as an Excel sheet
df.to_excel("fleet_test_inventory.xlsx", index=False)
print("🎯 Created 'fleet_test_inventory.xlsx' successfully!")