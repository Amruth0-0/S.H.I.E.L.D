# React Hook Template

```tsx
import { useEffect, useState } from "react";

export function useExample() {

    const [loading, setLoading] = useState(false);

    const [data, setData] = useState<any>(null);

    useEffect(() => {

        load();

    }, []);

    async function load() {

        setLoading(true);

        try {

            // API request

        } finally {

            setLoading(false);

        }

    }

    return {

        loading,

        data,

        reload: load,

    };

}
```

---

# Responsibilities

Hooks should

- Manage state
- Fetch data
- Encapsulate reusable logic
- Hide implementation details

---

# Should NOT

- Render JSX
- Contain styling
- Manipulate the DOM directly

---

# Naming

Always use

```text
useAudio()

useModeration()

useWebSocket()

useSession()
```

---

# Checklist

- [ ] Reusable
- [ ] Typed
- [ ] Error handling
- [ ] Loading state
- [ ] Tests