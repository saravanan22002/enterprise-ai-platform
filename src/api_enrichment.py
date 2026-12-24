
import requests
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
CUSTOMERS_FILE = BASE_DIR / "data" / "processed" / "customers_clean.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "customers_enriched.csv"

API_URL = "https://jsonplaceholder.typicode.com/users"


def fetch_external_data():
    """Fetch sample customer enrichment data from an external REST API."""
    try:
        response = requests.get(API_URL, timeout=10)
        response.raise_for_status()

        users = response.json()

        return pd.DataFrame([
            {
                "customer_id": user["id"],
                "external_city": user["address"]["city"],
                "external_company": user["company"]["name"],
                "external_website": user["website"],
            }
            for user in users
        ])

    except requests.exceptions.Timeout:
        print("API request timed out.")
    except requests.exceptions.HTTPError as error:
        print(f"HTTP error: {error}")
    except requests.exceptions.RequestException as error:
        print(f"API connection error: {error}")
    except (KeyError, TypeError, ValueError) as error:
        print(f"Invalid API response: {error}")

    return pd.DataFrame()


def enrich_customers():
    customers = pd.read_csv(CUSTOMERS_FILE)
    external_data = fetch_external_data()

    if external_data.empty:
        print("No external data received. Enrichment skipped.")
        return

    enriched = customers.merge(
        external_data,
        on="customer_id",
        how="left"
    )

    enriched.to_csv(OUTPUT_FILE, index=False)

    print("Customer enrichment completed!")
    print(f"Customers: {len(customers)}")
    print(f"Enriched records: {len(enriched)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    enrich_customers()
