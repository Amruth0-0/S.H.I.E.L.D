# React Component Template

```tsx
import React from "react";

interface ExampleProps {
    title: string;
}

const ExampleComponent: React.FC<ExampleProps> = ({
    title,
}) => {

    return (
        <section className="rounded-lg border bg-white p-4 shadow-sm">

            <h2 className="text-lg font-semibold">
                {title}
            </h2>

        </section>
    );
};

export default ExampleComponent;
```

---

# Guidelines

Components should

- Have one responsibility.
- Be reusable.
- Be strongly typed.
- Receive data through props.
- Avoid business logic.

---

# Folder

```text
components/

ExampleComponent/

ExampleComponent.tsx

index.ts
```

---

# Should NOT

- Fetch data directly
- Open WebSocket connections
- Perform heavy calculations
- Mutate shared state

---

# Checklist

- [ ] Typed props
- [ ] Responsive
- [ ] Accessible
- [ ] Reusable
- [ ] Tested