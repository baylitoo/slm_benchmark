// One icon family for the whole product. Components import the historical
// lucide names from "lucide-react"; the bundler and tsconfig alias that module
// here, so every icon in the app comes from Phosphor with one visual weight.
import type { ComponentType, SVGProps } from "react";
import {
  ArrowClockwise as PhArrowClockwise,
  ArrowCounterClockwise as PhArrowCounterClockwise,
  ArrowDown as PhArrowDown,
  ArrowLeft as PhArrowLeft,
  ArrowRight as PhArrowRight,
  ArrowSquareOut as PhArrowSquareOut,
  ArrowUUpLeft as PhArrowUUpLeft,
  ArrowUpRight as PhArrowUpRight,
  ArrowUp as PhArrowUp,
  ArrowsClockwise as PhArrowsClockwise,
  ArrowsSplit as PhArrowsSplit,
  Bank as PhBank,
  Binary as PhBinary,
  BookOpen as PhBookOpen,
  Books as PhBooks,
  Briefcase as PhBriefcase,
  Broadcast as PhBroadcast,
  Calculator as PhCalculator,
  CalendarDots as PhCalendarDots,
  CaretDoubleLeft as PhCaretDoubleLeft,
  CaretDown as PhCaretDown,
  CaretLeft as PhCaretLeft,
  CaretRight as PhCaretRight,
  CaretUp as PhCaretUp,
  CaretUpDown as PhCaretUpDown,
  ChartBar as PhChartBar,
  ChatText as PhChatText,
  Check as PhCheck,
  CheckCircle as PhCheckCircle,
  Circle as PhCircle,
  CircleNotch as PhCircleNotch,
  ClipboardText as PhClipboardText,
  Clock as PhClock,
  ClockCounterClockwise as PhClockCounterClockwise,
  Cloud as PhCloud,
  Code as PhCode,
  Coins as PhCoins,
  Columns as PhColumns,
  Compass as PhCompass,
  Copy as PhCopy,
  CornersOut as PhCornersOut,
  Cpu as PhCpu,
  Cube as PhCube,
  Database as PhDatabase,
  DownloadSimple as PhDownloadSimple,
  Envelope as PhEnvelope,
  Eraser as PhEraser,
  Eye as PhEye,
  EyeSlash as PhEyeSlash,
  FileArrowDown as PhFileArrowDown,
  FileArrowUp as PhFileArrowUp,
  FileCode as PhFileCode,
  FileLock as PhFileLock,
  FileMagnifyingGlass as PhFileMagnifyingGlass,
  FilePlus as PhFilePlus,
  FileText as PhFileText,
  FileX as PhFileX,
  Files as PhFiles,
  Fingerprint as PhFingerprint,
  Microphone as PhMicrophone,
  Waveform as PhWaveform,
  SpeakerHigh as PhSpeakerHigh,
  Flame as PhFlame,
  Flask as PhFlask,
  FloppyDisk as PhFloppyDisk,
  FlowArrow as PhFlowArrow,
  FolderOpen as PhFolderOpen,
  Gauge as PhGauge,
  GitBranch as PhGitBranch,
  GitDiff as PhGitDiff,
  Graph as PhGraph,
  HardDrive as PhHardDrive,
  HardDrives as PhHardDrives,
  Headset as PhHeadset,
  Heart as PhHeart,
  House as PhHouse,
  Info as PhInfo,
  Key as PhKey,
  Layout as PhLayout,
  Lightning as PhLightning,
  List as PhList,
  ListChecks as PhListChecks,
  ListNumbers as PhListNumbers,
  Lock as PhLock,
  MagicWand as PhMagicWand,
  MagnifyingGlass as PhMagnifyingGlass,
  Memory as PhMemory,
  Minus as PhMinus,
  Moon as PhMoon,
  Package as PhPackage,
  PaperPlaneRight as PhPaperPlaneRight,
  Paperclip as PhPaperclip,
  Path as PhPath,
  Pause as PhPause,
  PauseCircle as PhPauseCircle,
  PencilSimple as PhPencilSimple,
  PiggyBank as PhPiggyBank,
  Play as PhPlay,
  PlayCircle as PhPlayCircle,
  Plug as PhPlug,
  Plus as PhPlus,
  PlusCircle as PhPlusCircle,
  Power as PhPower,
  Prohibit as PhProhibit,
  Pulse as PhPulse,
  PushPin as PhPushPin,
  PushPinSlash as PhPushPinSlash,
  Receipt as PhReceipt,
  Robot as PhRobot,
  RocketLaunch as PhRocketLaunch,
  Scales as PhScales,
  Scan as PhScan,
  Scissors as PhScissors,
  Scroll as PhScroll,
  SealCheck as PhSealCheck,
  ShieldCheck as PhShieldCheck,
  ShieldSlash as PhShieldSlash,
  ShieldWarning as PhShieldWarning,
  SidebarSimple as PhSidebarSimple,
  SignIn as PhSignIn,
  SignOut as PhSignOut,
  SlidersHorizontal as PhSlidersHorizontal,
  Sparkle as PhSparkle,
  Square as PhSquare,
  SquaresFour as PhSquaresFour,
  Stack as PhStack,
  StackSimple as PhStackSimple,
  Sun as PhSun,
  Sword as PhSword,
  Table as PhTable,
  Tag as PhTag,
  Terminal as PhTerminal,
  Timer as PhTimer,
  Translate as PhTranslate,
  Trash as PhTrash,
  Tray as PhTray,
  TreeStructure as PhTreeStructure,
  TrendUp as PhTrendUp,
  Umbrella as PhUmbrella,
  UploadSimple as PhUploadSimple,
  Warning as PhWarning,
  WarningCircle as PhWarningCircle,
  WebhooksLogo as PhWebhooksLogo,
  Wrench as PhWrench,
  X as PhX,
  XCircle as PhXCircle,
} from "@phosphor-icons/react/dist/ssr";

export type LucideProps = SVGProps<SVGSVGElement> & { size?: number | string; strokeWidth?: number | string; absoluteStrokeWidth?: boolean };
export type LucideIcon = ComponentType<LucideProps>;

type PhosphorLike = ComponentType<Record<string, unknown>>;

function wrap(Icon: unknown, name: string): LucideIcon {
  const Ph = Icon as PhosphorLike;
  const Wrapped = ({ strokeWidth: _s, absoluteStrokeWidth: _a, size, ...rest }: LucideProps) => (
    <Ph weight="regular" size={size ?? "1em"} aria-hidden={rest["aria-label"] ? undefined : true} {...rest} />
  );
  Wrapped.displayName = name;
  return Wrapped;
}

export const Activity = wrap(PhPulse, "Activity");
export const AlertCircle = wrap(PhWarningCircle, "AlertCircle");
export const AlertTriangle = wrap(PhWarning, "AlertTriangle");
export const ArrowDown = wrap(PhArrowDown, "ArrowDown");
export const ArrowLeft = wrap(PhArrowLeft, "ArrowLeft");
export const ArrowRight = wrap(PhArrowRight, "ArrowRight");
export const ArrowUp = wrap(PhArrowUp, "ArrowUp");
export const ArrowUpRight = wrap(PhArrowUpRight, "ArrowUpRight");
export const BadgeCheck = wrap(PhSealCheck, "BadgeCheck");
export const Ban = wrap(PhProhibit, "Ban");
export const BarChart3 = wrap(PhChartBar, "BarChart3");
export const Binary = wrap(PhBinary, "Binary");
export const BookOpen = wrap(PhBookOpen, "BookOpen");
export const Bot = wrap(PhRobot, "Bot");
export const Boxes = wrap(PhCube, "Boxes");
export const Briefcase = wrap(PhBriefcase, "Briefcase");
export const Calculator = wrap(PhCalculator, "Calculator");
export const CalendarClock = wrap(PhCalendarDots, "CalendarClock");
export const Check = wrap(PhCheck, "Check");
export const CheckCircle2 = wrap(PhCheckCircle, "CheckCircle2");
export const ChevronDown = wrap(PhCaretDown, "ChevronDown");
export const ChevronLeft = wrap(PhCaretLeft, "ChevronLeft");
export const ChevronRight = wrap(PhCaretRight, "ChevronRight");
export const ChevronUp = wrap(PhCaretUp, "ChevronUp");
export const ChevronsLeft = wrap(PhCaretDoubleLeft, "ChevronsLeft");
export const ChevronsUpDown = wrap(PhCaretUpDown, "ChevronsUpDown");
export const Circle = wrap(PhCircle, "Circle");
export const CircleSlash = wrap(PhProhibit, "CircleSlash");
export const ClipboardCheck = wrap(PhClipboardText, "ClipboardCheck");
export const Clock = wrap(PhClock, "Clock");
export const Clock3 = wrap(PhClock, "Clock3");
export const Cloud = wrap(PhCloud, "Cloud");
export const Code2 = wrap(PhCode, "Code2");
export const Coins = wrap(PhCoins, "Coins");
export const Columns2 = wrap(PhColumns, "Columns2");
export const Compass = wrap(PhCompass, "Compass");
export const Copy = wrap(PhCopy, "Copy");
export const Cpu = wrap(PhCpu, "Cpu");
export const Database = wrap(PhDatabase, "Database");
export const Download = wrap(PhDownloadSimple, "Download");
export const Eraser = wrap(PhEraser, "Eraser");
export const ExternalLink = wrap(PhArrowSquareOut, "ExternalLink");
export const Eye = wrap(PhEye, "Eye");
export const EyeOff = wrap(PhEyeSlash, "EyeOff");
export const FileCheck2 = wrap(PhFileText, "FileCheck2");
export const FileCode2 = wrap(PhFileCode, "FileCode2");
export const FileDown = wrap(PhFileArrowDown, "FileDown");
export const FileLock2 = wrap(PhFileLock, "FileLock2");
export const FilePlus2 = wrap(PhFilePlus, "FilePlus2");
export const FileSearch = wrap(PhFileMagnifyingGlass, "FileSearch");
export const FileStack = wrap(PhFiles, "FileStack");
export const FileText = wrap(PhFileText, "FileText");
export const FileUp = wrap(PhFileArrowUp, "FileUp");
export const FileX2 = wrap(PhFileX, "FileX2");
export const Fingerprint = wrap(PhFingerprint, "Fingerprint");
export const Mic = wrap(PhMicrophone, "Mic");
export const AudioLines = wrap(PhWaveform, "AudioLines");
export const Volume2 = wrap(PhSpeakerHigh, "Volume2");
export const Flame = wrap(PhFlame, "Flame");
export const FlaskConical = wrap(PhFlask, "FlaskConical");
export const FolderOpen = wrap(PhFolderOpen, "FolderOpen");
export const Gauge = wrap(PhGauge, "Gauge");
export const GitBranch = wrap(PhGitBranch, "GitBranch");
export const GitCompare = wrap(PhGitDiff, "GitCompare");
export const HardDrive = wrap(PhHardDrive, "HardDrive");
export const Headset = wrap(PhHeadset, "Headset");
export const Heart = wrap(PhHeart, "Heart");
export const History = wrap(PhClockCounterClockwise, "History");
export const Home = wrap(PhHouse, "Home");
export const Inbox = wrap(PhTray, "Inbox");
export const Info = wrap(PhInfo, "Info");
export const KeyRound = wrap(PhKey, "KeyRound");
export const Landmark = wrap(PhBank, "Landmark");
export const Languages = wrap(PhTranslate, "Languages");
export const Layers = wrap(PhStack, "Layers");
export const Layers3 = wrap(PhStackSimple, "Layers3");
export const LayoutGrid = wrap(PhSquaresFour, "LayoutGrid");
export const LayoutTemplate = wrap(PhLayout, "LayoutTemplate");
export const Library = wrap(PhBooks, "Library");
export const ListChecks = wrap(PhListChecks, "ListChecks");
export const ListOrdered = wrap(PhListNumbers, "ListOrdered");
export const ListTree = wrap(PhTreeStructure, "ListTree");
export const Loader2 = wrap(PhCircleNotch, "Loader2");
export const Lock = wrap(PhLock, "Lock");
export const Maximize = wrap(PhCornersOut, "Maximize");
export const LogIn = wrap(PhSignIn, "LogIn");
export const LogOut = wrap(PhSignOut, "LogOut");
export const Mail = wrap(PhEnvelope, "Mail");
export const MemoryStick = wrap(PhMemory, "MemoryStick");
export const Menu = wrap(PhList, "Menu");
export const MessageSquare = wrap(PhChatText, "MessageSquare");
export const MessageSquareText = wrap(PhChatText, "MessageSquareText");
export const Minus = wrap(PhMinus, "Minus");
export const Moon = wrap(PhMoon, "Moon");
export const Network = wrap(PhGraph, "Network");
export const PackagePlus = wrap(PhPackage, "PackagePlus");
export const PanelLeft = wrap(PhSidebarSimple, "PanelLeft");
export const Paperclip = wrap(PhPaperclip, "Paperclip");
export const Pause = wrap(PhPause, "Pause");
export const PauseCircle = wrap(PhPauseCircle, "PauseCircle");
export const Pencil = wrap(PhPencilSimple, "Pencil");
export const PiggyBank = wrap(PhPiggyBank, "PiggyBank");
export const Pin = wrap(PhPushPin, "Pin");
export const PinOff = wrap(PhPushPinSlash, "PinOff");
export const Play = wrap(PhPlay, "Play");
export const PlayCircle = wrap(PhPlayCircle, "PlayCircle");
export const Plug = wrap(PhPlug, "Plug");
export const Plus = wrap(PhPlus, "Plus");
export const PlusCircle = wrap(PhPlusCircle, "PlusCircle");
export const Power = wrap(PhPower, "Power");
export const PowerOff = wrap(PhPower, "PowerOff");
export const Radio = wrap(PhBroadcast, "Radio");
export const Receipt = wrap(PhReceipt, "Receipt");
export const RefreshCw = wrap(PhArrowsClockwise, "RefreshCw");
export const Rocket = wrap(PhRocketLaunch, "Rocket");
export const RotateCcw = wrap(PhArrowCounterClockwise, "RotateCcw");
export const RotateCw = wrap(PhArrowClockwise, "RotateCw");
export const Route = wrap(PhPath, "Route");
export const Save = wrap(PhFloppyDisk, "Save");
export const Scale = wrap(PhScales, "Scale");
export const ScanEye = wrap(PhScan, "ScanEye");
export const ScanSearch = wrap(PhScan, "ScanSearch");
export const ScanText = wrap(PhScan, "ScanText");
export const Scissors = wrap(PhScissors, "Scissors");
export const ScrollText = wrap(PhScroll, "ScrollText");
export const Search = wrap(PhMagnifyingGlass, "Search");
export const Send = wrap(PhPaperPlaneRight, "Send");
export const Server = wrap(PhHardDrives, "Server");
export const ServerCog = wrap(PhHardDrives, "ServerCog");
export const ShieldAlert = wrap(PhShieldWarning, "ShieldAlert");
export const ShieldCheck = wrap(PhShieldCheck, "ShieldCheck");
export const ShieldX = wrap(PhShieldSlash, "ShieldX");
export const SlidersHorizontal = wrap(PhSlidersHorizontal, "SlidersHorizontal");
export const Sparkles = wrap(PhSparkle, "Sparkles");
export const Split = wrap(PhArrowsSplit, "Split");
export const Square = wrap(PhSquare, "Square");
export const Sun = wrap(PhSun, "Sun");
export const Swords = wrap(PhSword, "Swords");
export const Table2 = wrap(PhTable, "Table2");
export const Tags = wrap(PhTag, "Tags");
export const Terminal = wrap(PhTerminal, "Terminal");
export const Timer = wrap(PhTimer, "Timer");
export const Trash2 = wrap(PhTrash, "Trash2");
export const TrendingUp = wrap(PhTrendUp, "TrendingUp");
export const Umbrella = wrap(PhUmbrella, "Umbrella");
export const Undo2 = wrap(PhArrowUUpLeft, "Undo2");
export const Upload = wrap(PhUploadSimple, "Upload");
export const Wand2 = wrap(PhMagicWand, "Wand2");
export const Webhook = wrap(PhWebhooksLogo, "Webhook");
export const Workflow = wrap(PhFlowArrow, "Workflow");
export const Wrench = wrap(PhWrench, "Wrench");
export const X = wrap(PhX, "X");
export const XCircle = wrap(PhXCircle, "XCircle");
export const Zap = wrap(PhLightning, "Zap");
