# SOP: Order Fulfilment

Owner: Tarun Shetty. Last reviewed: February 2026.

1. Shopify orders sync to the warehouse sheet every 15 minutes. Tarun's team prints pick lists at 10:30 am and 1:30 pm.
2. Picker pulls items by SKU and bin. Bin codes look like `A3-07` (aisle, shelf-bay).
3. QC at the packing table: check tag, stitching, stains. Anything failing goes to the red tray, and the order is put on hold. Tell support in the #ops channel.
4. Pack. Folded items go in a polybag, then the brand box. Sarees go in a muslin pouch. Lehengas go in a garment bag in a larger box.
5. Print the courier label. Delhivery by default. Use Blue Dart if the customer chose express.
6. Scan the parcel out in the dispatch app. Courier pickup is at 5 pm daily, except Sunday.
7. Mark the order Fulfilled in Shopify. This sends the tracking message to the customer.

Weight rule: if the real weight differs from the Shopify weight by more than 100 g, correct the product weight. Wrong weights cause courier surcharges.
