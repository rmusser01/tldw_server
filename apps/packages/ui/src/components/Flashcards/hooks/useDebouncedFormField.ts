import { Form, type FormInstance } from "antd"
import { useDebounce } from "@/hooks/useDebounce"

/**
 * Hook to debounce form field value for preview rendering.
 * Useful for avoiding expensive re-renders on every keystroke.
 */
export function useDebouncedFormField<T extends object>(
  form: FormInstance<T>,
  name: string,
  delay = 300
): string {
  const value = Form.useWatch(name, form as FormInstance)
  return useDebounce(value ?? "", delay)
}
