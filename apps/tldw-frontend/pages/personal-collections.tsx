import dynamic from "next/dynamic"

export default dynamic(() => import("@/routes/option-personal-collections"), { ssr: false })
