from company_whitelist import is_whitelisted

# Test if Microsoft is whitelisted
result = is_whitelisted("Microsoft")
print(f"Microsoft is whitelisted: {result}")

# Test if Microsoft Research is whitelisted
result2 = is_whitelisted("Microsoft Research")
print(f"Microsoft Research is whitelisted: {result2}")

# Show all whitelisted companies
from company_whitelist import get_all_whitelisted
companies = get_all_whitelisted()
print(f"\nTotal whitelisted companies: {len(companies)}")
print("Microsoft" in companies)