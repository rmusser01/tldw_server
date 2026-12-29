import * as antd from "antd"

const resolveAntdApp = (): typeof antd.App | undefined => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "App") ? antd.App : undefined
  } catch {
    return undefined
  }
}

const resolveStaticModal = (): typeof antd.Modal => {
  try {
    return Object.prototype.hasOwnProperty.call(antd, "Modal")
      ? antd.Modal
      : ({} as typeof antd.Modal)
  } catch {
    return {} as typeof antd.Modal
  }
}

const antdApp = resolveAntdApp()
const useAntdAppSafe: () => Partial<ReturnType<typeof antd.App.useApp>> =
  typeof antdApp?.useApp === "function" ? antdApp.useApp : () => ({})

export const useAntdModal = () => {
  const app = useAntdAppSafe()
  const appModal = app?.modal
  if (appModal && typeof appModal.confirm === "function") {
    return appModal
  }
  return resolveStaticModal()
}
