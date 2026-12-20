import json
import urllib.request

records = ["19057635", "18831239"]

for record_id in records:
    url = f"https://zenodo.org/api/records/{record_id}"

    print("\n" + "=" * 70)
    print("Zenodo record:", record_id)

    try:
        with urllib.request.urlopen(url) as response:
            data = json.loads(response.read().decode())

        metadata = data.get("metadata", {})

        print("Title:", metadata.get("title"))
        print("Publication date:", metadata.get("publication_date"))
        print("Created:", data.get("created"))
        print("DOI:", metadata.get("doi"))
        print("Resource type:", metadata.get("resource_type"))
        print("Creators:", [
            creator.get("name")
            for creator in metadata.get("creators", [])
        ])

    except Exception as error:
        print("Could not verify:", error)