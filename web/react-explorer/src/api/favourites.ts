/**
 * Client for /api/favourites: starred experiments (explaneat/analysis/favourites.py).
 * One file, $EXPLANEAT_FAVOURITES_FILE (default ~/.explaneat/favourites.json), never DB rows.
 * Not available in the static appendix.
 */
const API_BASE = "/api/favourites";

export type Favourite = {
  experiment_id: string;
  experiment_name?: string | null;
  /** the genome to open (the explained one); absent: the experiment's best genome */
  genome_id?: string | null;
  label?: string | null;
  note?: string;
  tags?: string[];
  added_at?: string;
  updated_at?: string;
};

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json() as Promise<T>;
}

export async function listFavourites(): Promise<Favourite[]> {
  return (await req<{ favourites: Favourite[] }>(API_BASE)).favourites;
}

export async function setFavourite(experimentId: string, fields: Partial<Favourite>): Promise<Favourite> {
  return req<Favourite>(`${API_BASE}/${experimentId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(fields),
  });
}

export async function removeFavourite(experimentId: string): Promise<void> {
  await req(`${API_BASE}/${experimentId}`, { method: "DELETE" });
}
