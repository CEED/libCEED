!-----------------------------------------------------------------------
      program test
      implicit none
      include 'ceed/fortran.h'

      integer ceed,err
      integer i,x,y,n
      integer*8 aoffset
      real*8 a(10)
      real*8 diff
      character arg*32

      call getarg(1,arg)

      call ceedinit(trim(arg)//char(0),ceed,err)

      n=10

      call ceedvectorcreate(ceed,n,x,err)
      call ceedvectorcreate(ceed,n,y,err)

      ! set strided
      call ceedvectorsetvalue(x,1d0,err)
      call ceedvectorsetvaluestrided(x,2,-1,3,42d0,err)

      call ceedvectorgetarrayread(x,ceed_mem_host,a,aoffset,err)
      do i=1,10
        if (mod(i-3,3)==0) then
          diff=a(i+aoffset)-42.0
        else
          diff=a(i+aoffset)-1.0
        endif
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error setting x at index ',i,' copied: ',a(i+aoffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(x,a,aoffset,err)

      ! copy strided
      call ceedvectorsetvalue(y,0d0,err)
      call ceedvectorcopystrided(x,2,-1,3,y,err)

      call ceedvectorgetarrayread(y,ceed_mem_host,a,aoffset,err)
      do i=1,10
        if (mod(i-3,3)==0) then
          diff=a(i+aoffset)-42.0
        else
          diff=a(i+aoffset)
        endif
        if (abs(diff)>1.0D-15) then
! LCOV_EXCL_START
          write(*,*) 'Error setting x at index ',i,' copied: ',a(i+aoffset),' error: ',diff
! LCOV_EXCL_STOP
        endif
      enddo
      call ceedvectorrestorearrayread(y,a,aoffset,err)

      call ceedvectordestroy(x,err)
      call ceedvectordestroy(y,err)
      call ceeddestroy(ceed,err)

      end
!-----------------------------------------------------------------------
