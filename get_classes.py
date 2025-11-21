from pathlib import Path

label_folder = Path("dataset_clean/labels/train")

classes = set()

for txt in label_folder.glob("*.txt"):
    with open(txt, "r") as f:
        for line in f:
            if line.strip():
                class_id = int(line.split()[0])
                classes.add(class_id)

print("Classes found (IDs):", sorted(classes))
print("Total classes:", len(classes))
