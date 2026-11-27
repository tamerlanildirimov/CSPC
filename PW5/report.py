import os
import pandas as pd


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("results/events.csv")

    closest_row = df.loc[df["R_km"].idxmin()]
    strongest_row = df.loc[df["M"].idxmax()]

    lines = ["Earthquake Summary Report", "=" * 25, ""]
    for _, row in df.iterrows():
        lines.append(
            f"Record {row['event']}: t_P = {row['t_p_s']} s, t_S = {row['t_s_s']} s, "
            f"distance R = {row['R_km']} km, origin time = {row['t_origin_s']} s, "
            f"PGV = {row['PGV_cm_s']} cm/s, magnitude M = {row['M']}."
        )

    lines.append("")
    lines.append(f"Closer earthquake: {closest_row['event']} (R = {closest_row['R_km']} km).")
    lines.append(f"Stronger earthquake: {strongest_row['event']} (M = {strongest_row['M']}).")

    with open("results/report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
