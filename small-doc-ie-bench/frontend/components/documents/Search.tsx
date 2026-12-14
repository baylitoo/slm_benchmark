"use client";

import { useState } from "react";
import { CollectionView } from "./search/CollectionView";
import { CollectionsList } from "./search/CollectionsList";
import { useModelOptions } from "./search/useModelOptions";

export function Search({ active }: { active: boolean }) {
  const [selected, setSelected] = useState<string | null>(null);
  const models = useModelOptions();
  if (selected) {
    return (
      <CollectionView
        key={selected}
        active={active}
        name={selected}
        models={models}
        onBack={() => setSelected(null)}
      />
    );
  }
  return <CollectionsList active={active} models={models} onOpen={setSelected} />;
}
