import { App, Modal } from "antd"

export const useAntdModal = () => {
  const { modal } = App.useApp()
  if (modal && typeof modal.confirm === "function") {
    return modal
  }
  return Modal
}
