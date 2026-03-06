import csv

def load_csv(filename):
    dataset = []
    label_class = []
    count0, count1 = 0, 0

    with open(filename) as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue

            if row[0] == '0' and count0 < 500:
                dataset.append(row)
                label_class.append(row[0])
                count0 += 1

            elif row[0] == '1' and count1 < 500:
                dataset.append(row)
                label_class.append(row[0])
                count1 += 1

            if count0 + count1 == 1000:
                break

    return dataset, label_class